// Adversarial test for the TENSOR unit's writeback-stall freeze discipline
// (gpu_architectural_spec.md sec 4.6.1 "TENSOR is a canonical frozen unit" +
// sec 4.7).
//
// Claim under test: TENSOR never presents at the writeback arbiter (it is
// off-arbiter, sec 4.6.1/4.7), but it is still added to the set of units
// whose commit() gates on the GLOBAL writeback stall. So on a cycle where an
// UNRELATED collision (a load preempting a due ALU/MUL/divide writeback,
// sec 4.7's "fixed_writeback_preempted_cycles" source) asserts the stall,
// TENSOR's own stream-slot advancement and completion event must ALSO
// freeze -- even though TENSOR itself has nothing to do with the GPRF port
// contention that caused the stall. A completion that would have landed on
// the stalled cycle must be delayed to the very next non-stalled cycle,
// never lost, never doubled.
//
// This is a genuine cross-unit synchronization claim: it is possible to
// build a TENSOR unit whose commit() is NOT gated on the global stall (only
// on its own local conditions) and have every other single-unit test in
// test_tensor_orchestrator.cpp / test_twait_interlock.cpp still pass, because
// those files never engineer a *coincidence* between an external writeback
// stall and a due tensor completion. This file's whole job is to force that
// coincidence and prove it is handled correctly.
//
// ---------------------------------------------------------------------------
// Observability (see test_tensor_orchestrator.cpp's file header for the full
// discussion): TimingModel does not expose the Scoreboard/TensorUnit objects
// it owns, so there is no current_outstanding_tensor() reachable here. The
// two instruments used below are both real Stats/snapshot surfaces:
//   (a) Stats::fixed_writeback_preempted_cycles -- incremented by
//       WritebackArbiter::evaluate() exactly on a cycle where a load (LDST
//       source) preempts a DUE fixed-latency/divide writeback (sec 4.7).
//       This is the writeback-stall "cause" counter: it names the
//       ARBITRATION cycle. The stall is REGISTERED, so the cycle the domain
//       actually holds on is the NEXT one, and that cycle is counted by
//       Stats::writeback_frozen_cycles. Both cumulative values are sampled
//       every tick; a same-cycle delta of 1 on the frozen counter identifies
//       a genuinely frozen cycle, and the +1 relation between the two is
//       asserted tick-by-tick below rather than assumed.
//   (b) Stats::tensor_mma_count -- incremented in TensorUnit::commit() once
//       per RETIRED TMMA, below the freeze gate (sec 4.6.1). This program
//       uses ONLY TMMA ops (no TMEMLD/TMEMZ), so tensor_mma_count's
//       cumulative value IS the total tensor-retirement count and its
//       per-tick delta (0 or 1, since completions are strictly serialized
//       through the FIFO head) is the per-tick RETIREMENT signal the
//       coincidence detector needs. Note this is the frozen half of the
//       completion: the outstanding-tensor counter DECREMENT is outside the
//       writeback-stall freeze (sec 8) and deliberately does land on
//       stalled cycles -- that edge is guarded by
//       test_scoreboard_ungated_commit.cpp, not here.
// Both counters are genuine backward/committed Stats fields -- not something
// added to production code for this test.
// ---------------------------------------------------------------------------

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

// ---- file-local encoders (shared ones come from rv32_encode.h) -------------
// u_type / LUI kept local: this file's u_type takes a pre-shifted 20-bit field
// (imm20 << 12), diverging from the full-32-bit-value variant elsewhere.
uint32_t u_type(uint32_t imm20, uint32_t rd, uint32_t opcode) {
    return (imm20 << 12) | (rd << 7) | opcode;
}
uint32_t LUI(uint32_t rd, uint32_t imm20) {
    return u_type(imm20, rd, isa::OP_LUI);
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

// Appends `block` to `prog`, returning the (word) index `block` starts at.
size_t append_block(std::vector<uint32_t>& prog, const std::vector<uint32_t>& block) {
    size_t start = prog.size();
    prog.insert(prog.end(), block.begin(), block.end());
    return start;
}

// Builds one "memory/ALU contention" warp block: a loop of a global LW
// (compulsory miss on the first access, coalesced HIT on every subsequent
// access to the same address -- a short, fast turnaround so many loop
// iterations fit in a given cycle budget) followed by RAW-dependent ALU and
// MUL ops (both fixed-latency, both reserve a binding writeback-bitmap slot,
// sec 4.3). `phase_padding` inserts a unique, warp-specific number of
// harmless ADDIs into the loop body so different mem warps -- and the
// tensor warp's fixed ~16/17-cycle completion heartbeat -- drift out of
// lockstep with each other over hundreds of cycles, instead of staying
// rigidly in phase (which would make a stall-vs-completion coincidence a
// near-zero-probability event no matter how long the run is). Every
// iteration is a real gather-buffer retirement (LW) racing two real
// fixed-latency reserved-slot writebacks (ADDI at +3, MUL at +5, sec 4.7)
// from concurrently running sibling warps -- this is the LDST-over-due-fixed
// collision source (sec 4.7) that increments fixed_writeback_preempted_cycles.
std::vector<uint32_t> make_mem_block(uint32_t base_hi20, int32_t iterations,
                                      int32_t phase_padding) {
    std::vector<uint32_t> b;
    b.push_back(LUI(1, base_hi20));       // 0: x1 = base (upper 20 bits; low 12 = 0)
    b.push_back(ADDI(11, 0, iterations)); // 1: x11 = iteration counter
    const size_t loop_start = b.size();   // local index 2
    b.push_back(LW(5, 1, 0));             // 2: x5 = mem[x1] (repeated addr: hit after 1st)
    b.push_back(ADDI(6, 5, 1));           // 3: x6 = x5 + 1            (ALU, +3 fixed)
    b.push_back(MUL(7, 6, 6));            // 4: x7 = x6 * x6           (MUL, +5 fixed)
    for (int32_t p = 0; p < phase_padding; ++p) {
        b.push_back(ADDI(8, 8, 1));       // warp-specific filler: desyncs loop period
    }
    b.push_back(ADDI(11, 11, -1));        // x11 -= 1
    const size_t bne_idx = b.size();
    b.push_back(0);  // placeholder BNE back to loop_start
    b[bne_idx] = BNE(11, 0, static_cast<int32_t>((static_cast<int64_t>(loop_start) -
                                                    static_cast<int64_t>(bne_idx)) * 4));
    b.push_back(ECALL());
    return b;
}

// The tensor warp's block: keeps the orchestrator FIFO continuously fed by
// looping TMMA.LO into the same row for `iterations` iterations (the
// tensor-FIFO occupancy gate, sec 4.3, naturally throttles issue to the
// steady-state 16-cycle completion cadence once the FIFO fills), then drains
// with TWAIT and reads the tile back with TMEMRD for an end-to-end
// functional check.
std::vector<uint32_t> make_tensor_block(int32_t iterations, int32_t tmem_row,
                                        int32_t phase_prologue = 0) {
    std::vector<uint32_t> b;
    for (int32_t p = 0; p < phase_prologue; ++p) {
        b.push_back(ADDI(9, 9, 1));  // shifts the completion cadence phase
    }
    b.push_back(ADDI(1, 0, 0));    // x1 = a_base = 0 (SMEM addr of A)
    b.push_back(ADDI(2, 0, 512));  // 1: x2 = b_base = 512 (SMEM addr of B)
    b.push_back(ADDI(20, 0, iterations));  // 2: loop counter
    // loop_start = local idx 3
    b.push_back(TMMA_LO(2, 1, tmem_row));  // 3
    b.push_back(ADDI(20, 20, -1));         // 4
    b.push_back(BNE(20, 0, static_cast<int32_t>((3 - 5) * 4)));  // 5
    b.push_back(TWAIT());                  // 6: drain to 0
    b.push_back(TMEMRD(10, tmem_row));     // 7
    b.push_back(ECALL());                  // 8
    return b;
}

struct CycleRecord {
    uint64_t cycle = 0;
    uint64_t tensor_mma_count = 0;
    uint64_t preempted_cycles = 0;
    uint64_t frozen_cycles = 0;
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
        rec.preempted_cycles = stats.fixed_writeback_preempted_cycles;
        rec.frozen_cycles = stats.writeback_frozen_cycles;
        result.history.push_back(rec);
        if (!cont) {
            result.completed = true;
            break;
        }
        if (rec.cycle >= max_cycles) break;
    }
    return result;
}

}  // namespace

TEST_CASE("TensorStallCoincidence: a frozen cycle never carries a tensor "
          "completion, and a completion due on a frozen cycle lands exactly once, "
          "delayed to the next running cycle",
          "[integration][tensor][timing][contention]") {
    // 4 warps (config default): warp 0 chains TMMAs; warps 1-3 each run a
    // steady LW(miss)+ALU+MUL loop that is the writeback-stall source.
    constexpr int32_t kTmmaIters = 150;     // ~36 + 149*16 ~= 2420 cycles alone: a long window
    constexpr int32_t kMemIters = 400;      // dense LDST/ALU/MUL traffic spanning that window
    constexpr int32_t kTmemRow = 5;
    // Filler instructions ahead of the tensor block shift the TMMA chain's
    // completion cadence relative to the mem warps' stall pattern. The
    // interleave is a property of the whole machine's periods — the 4-lane
    // multiply unit's 8-cycle issue spacing (spec sec 4.3/4.4) and the L1's
    // own client cadence and miss schedule (sec 5.3) both set it — so the
    // phase that puts a completion next to a freeze is chosen against a
    // measurement rather than derived, and it has to be re-measured whenever
    // either period moves — including when the freeze itself moves, as it
    // does under the registered writeback stall, whose frozen cycle is one
    // past the arbitration cycle, and the tensor array's in-array latency,
    // which sets where in the window each completion falls. Measured
    // coincidence counts across a 0..100 sweep are non-zero only at 10 (1),
    // 25 (3), 34 (1), 39 (3), 41 (3), 43 (1), 49 (2), 52 (2), 54 (2), 56 (2),
    // 58 (2), 59 (1), 61 (3), 73 (3), 77 (2), 78 (3), 81 (2), 84 (3), 93 (3)
    // and 95 (4). 58 is taken because it sits in the densest band, 52..61,
    // where its neighbours at 56 and 59 are also non-zero, so it is not a
    // knife edge — the claim needs only one coincidence.
    constexpr int32_t kTensorPhasePrologue = 58;

    SimConfig config;
    config.num_warps = 4;
    config.start_pc = 0;
    config.instruction_buffer_depth = 3;
    // One-beat line port: the mem-warp loop periods and phase paddings above
    // are tuned against single-cycle load-hit turnaround so the completion
    // heartbeat and the stall cycles drift through each other. A multi-beat
    // line port stretches every loop period by the extra hit-extraction
    // beats, and the shifted harmonics can keep the two streams disjoint for
    // the whole run, starving the coincidence this test exists to provoke.
    // The banked quarter port is defined only at the 8-lane beat width
    // (validate() rejects any other), so the one-beat anchor also selects
    // the unconditional whole-line port.
    config.line_port_beat_lanes = 32;
    config.l1_banked_line_port = false;
    FunctionalModel model(config);

    std::vector<uint32_t> prog;
    // Dispatcher: warp_id 1/2/3 -> mem block; warp_id 0 -> tensor block
    // (unconditional fallthrough branch after the three false comparisons).
    prog.push_back(CSRRS(6, isa::CSR_WARP_ID));  // 0
    prog.push_back(ADDI(30, 0, 1));                      // 1
    size_t br1_idx = prog.size();
    prog.push_back(0);  // 2: BEQ x6,x30,-> mem1 (patched)
    prog.push_back(ADDI(30, 0, 2));                      // 3
    size_t br2_idx = prog.size();
    prog.push_back(0);  // 4: BEQ x6,x30,-> mem2 (patched)
    prog.push_back(ADDI(30, 0, 3));                      // 5
    size_t br3_idx = prog.size();
    prog.push_back(0);  // 6: BEQ x6,x30,-> mem3 (patched)
    size_t br4_idx = prog.size();
    prog.push_back(0);  // 7: BEQ x0,x0,-> tensor (patched, unconditional)

    // Distinct phase-padding per warp (0/1/2 extra filler ADDIs) so each mem
    // warp's loop period is slightly different, continuously drifting phase
    // relative to its siblings and to the tensor warp's own heartbeat.
    size_t mem1_start = append_block(prog, make_mem_block(0x10, kMemIters, 0));
    size_t mem2_start = append_block(prog, make_mem_block(0x11, kMemIters, 1));
    size_t mem3_start = append_block(prog, make_mem_block(0x12, kMemIters, 2));
    size_t tensor_start = append_block(prog, make_tensor_block(kTmmaIters, kTmemRow, kTensorPhasePrologue));

    prog[br1_idx] = BEQ(6, 30, static_cast<int32_t>((mem1_start - br1_idx) * 4));
    prog[br2_idx] = BEQ(6, 30, static_cast<int32_t>((mem2_start - br2_idx) * 4));
    prog[br3_idx] = BEQ(6, 30, static_cast<int32_t>((mem3_start - br3_idx) * 4));
    prog[br4_idx] = BEQ(0, 0, static_cast<int32_t>((tensor_start - br4_idx) * 4));

    for (size_t i = 0; i < prog.size(); ++i) {
        model.instruction_memory().write(static_cast<uint32_t>(i), prog[i]);
    }
    model.init_kernel(config);

    // Stage the TMMA tile AFTER init_kernel() zeroes the scratchpad (sec 6.6):
    // A is a scaled identity (A[i][i]=2, else 0); B is constant 3. LO-half
    // output row i, col j = A[i][i]*B[i][j] = 6 for every i, j.
    auto a_val = [](uint32_t i, uint32_t k) -> int8_t { return (i == k) ? 2 : 0; };
    auto b_val = [](uint32_t, uint32_t) -> int8_t { return 3; };
    for (uint32_t row = 0; row < TENSOR_ARRAY_DIM; ++row) {
        for (uint32_t col = 0; col < TENSOR_ARRAY_DIM; ++col) {
            model.shared_memory().write_byte(0 + row * TENSOR_ARRAY_DIM + col,
                                              static_cast<uint8_t>(a_val(row, col)));
            model.shared_memory().write_byte(512 + row * TENSOR_ARRAY_DIM + col,
                                              static_cast<uint8_t>(b_val(row, col)));
        }
    }

    Stats stats;
    // Budget sized for the 4-stage ALU schedule (spec sec 4.6): each mem-loop
    // iteration carries a BNE resolve at issue+5 and two RAW ALU-chain links
    // at +7, so the composed 4-warp run lands well past 20k cycles.
    RunResult r = run_and_record(config, model, stats, 40000);
    REQUIRE(r.completed);

    // Sanity: this program actually produced real freeze cycles and real
    // tensor completions -- otherwise every assertion below is vacuous.
    REQUIRE(stats.fixed_writeback_preempted_cycles > 0);
    REQUIRE(stats.writeback_frozen_cycles > 0);
    REQUIRE(stats.tensor_mma_count == static_cast<uint64_t>(kTmmaIters));

    // Per-tick deltas.
    std::vector<int> event_at(r.history.size(), 0);
    std::vector<int> frozen_at(r.history.size(), 0);
    std::vector<int> completion_at(r.history.size(), 0);
    uint64_t prev_preempted = 0;
    uint64_t prev_frozen = 0;
    uint64_t prev_mma = 0;
    for (size_t i = 0; i < r.history.size(); ++i) {
        uint64_t p = r.history[i].preempted_cycles;
        uint64_t z = r.history[i].frozen_cycles;
        uint64_t m = r.history[i].tensor_mma_count;
        REQUIRE(p - prev_preempted <= 1);  // at most one preemption event/cycle
        REQUIRE(z - prev_frozen <= 1);     // at most one frozen cycle/cycle
        REQUIRE(m - prev_mma <= 1);        // at most one tensor completion/cycle (global invariant)
        event_at[i] = static_cast<int>(p - prev_preempted);
        frozen_at[i] = static_cast<int>(z - prev_frozen);
        completion_at[i] = static_cast<int>(m - prev_mma);
        prev_preempted = p;
        prev_frozen = z;
        prev_mma = m;
    }

    // -----------------------------------------------------------------
    // The registration itself (sec 4.7): the arbitration event at cycle N
    // freezes the domain at cycle N+1, never at N. A combinationally
    // consumed stall -- or a stall registered twice -- breaks this equality
    // on the first collision in the run. Nothing else in the suite binds the
    // two counters to each other over a real workload.
    // -----------------------------------------------------------------
    REQUIRE(frozen_at[0] == 0);
    for (size_t i = 1; i < r.history.size(); ++i) {
        INFO("cycle " << r.history[i].cycle);
        REQUIRE(frozen_at[i] == event_at[i - 1]);
    }
    // One frozen cycle per event, over the whole run.
    REQUIRE(stats.writeback_frozen_cycles == stats.fixed_writeback_preempted_cycles);

    // -----------------------------------------------------------------
    // Global invariant: a RETIREMENT (FIFO pop, tensor_mma_count) NEVER
    // lands on a FROZEN cycle. This is the direct assertion of the frozen
    // half of "TENSOR is a canonical frozen unit" -- if the pop path of
    // TensorUnit::commit() were NOT gated on the registered writeback stall,
    // some retirement would eventually coincide with a frozen cycle over
    // this many-hundred-cycle run and this loop would catch it as a hard
    // failure, not a missed opportunity. Note the collision cycle itself is
    // a RUNNING cycle now, so a unit that (wrongly) froze on the arbitration
    // cycle instead would also be caught: its retirements would avoid the
    // wrong cycles and land on the frozen ones. (The outstanding-tensor
    // DECREMENT is the un-frozen half, sec 8, and is asserted elsewhere.)
    // -----------------------------------------------------------------
    for (size_t i = 0; i < r.history.size(); ++i) {
        INFO("cycle " << r.history[i].cycle);
        const bool frozen_and_completion_same_tick =
            (frozen_at[i] == 1) && (completion_at[i] == 1);
        REQUIRE_FALSE(frozen_and_completion_same_tick);
    }

    // -----------------------------------------------------------------
    // Coincidence detector: a tick i that was FROZEN (frozen_at == 1) but
    // carried no completion (completion_at == 0), AND the very next running
    // tick j > i shows a completion (completion_at == 1). This is the
    // positive proof that a completion which was due on the frozen cycle was
    // not lost, but genuinely delayed to the next opportunity -- a stubbed
    // 0-cycle tensor unit could never produce this pattern (it has no notion
    // of "due this cycle, held over"), and a broken/ungated TENSOR commit
    // would either show the completion smeared across the frozen cycle
    // itself (caught above) or would show it arriving with no adjacent
    // freeze at all (no signal here, just missing correlation).
    // -----------------------------------------------------------------
    size_t coincidence_count = 0;
    for (size_t i = 0; i < r.history.size(); ++i) {
        if (frozen_at[i] != 1 || completion_at[i] != 0) continue;
        size_t j = i + 1;
        while (j < r.history.size() && frozen_at[j] == 1) ++j;
        if (j < r.history.size() && completion_at[j] == 1) {
            ++coincidence_count;
        }
    }
    INFO("coincidence_count = " << coincidence_count
                                 << ", total frozen cycles = " << stats.writeback_frozen_cycles
                                 << ", total tensor completions = " << stats.tensor_mma_count);
    REQUIRE(coincidence_count > 0);

    // -----------------------------------------------------------------
    // Every issued tensor op eventually decrements exactly once: total
    // decrements (tensor_mma_count) equals total issues (kTmmaIters, a
    // statically known quantity -- the loop always executes exactly
    // kTmmaIters times, no data-dependent branching besides the fixed
    // countdown).
    // -----------------------------------------------------------------
    REQUIRE(stats.tensor_mma_count == static_cast<uint64_t>(kTmmaIters));

    // -----------------------------------------------------------------
    // Functional correctness: the TMEMRD read matches the hand-computed
    // reference tile, confirming the run's TMMAs were wired to the right
    // TMEM row throughout (not just timed correctly). TMMA is
    // accumulate-only into TMEM (sec 2.2: "Accumulate-only into TMEM;
    // overwrite via TMEMLD/TMEMZ") -- every one of the kTmmaIters loop
    // iterations issues into the SAME row with the SAME A/B tile, so the
    // hand-computed reference is kTmmaIters * (per-TMMA contribution),
    // not a single tile's value.
    // -----------------------------------------------------------------
    const int32_t expected_lo = kTmmaIters * 6;  // per-TMMA contribution = A[i][i]*B[i][j] = 2*3
    for (uint32_t lane = 0; lane < 16; ++lane) {
        REQUIRE(static_cast<int32_t>(model.register_file().read(0, lane, 10)) == expected_lo);
    }
    for (uint32_t lane = 16; lane < WARP_SIZE; ++lane) {
        REQUIRE(model.register_file().read(0, lane, 10) == 0);  // HI half never written
    }
}
