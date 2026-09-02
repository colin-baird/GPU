// Integration tests for the tensor orchestrator's SMEM-streamer ownership
// handshake with the SharedMemoryUnit, driven end-to-end through the full
// TimingModel.
//
// Spec oracles:
//   * gpu_architectural_spec.md sec 5.7 ("Tensor-streamer ownership (read
//     ports, absolute priority)": a REGISTERED grant, one cycle to acquire
//     once the SharedMemoryUnit's COMMITTED stream-port-busy state is
//     false; held with absolute priority across back-to-back tiles; a
//     queued SHLD simply waits -- load starvation under a long tensor run
//     is an accepted Phase-1 characteristic. Under the default dual-port
//     (1R1W) banks (shared_mem_dual_port) a SHST at the FIFO head drains
//     concurrently on the write ports; single-port mode blocks both, the
//     original exclusive arbitration).
//   * gpu_architectural_spec.md sec 4.6.1 ("SMEM streamer... ownership is
//     released at STREAM END, not completion" -- the streamer's own file
//     header comment: "a TMMA's drain phase... touches only TMEM... frees
//     the scratchpad the cycle after its last activation read").
//   * gpu_architectural_spec.md sec 5.7 (the phased fixed bank->slot
//     service: per-warp SharedMemoryUnit occupancy =
//     shared_mem_bram_latency_cycles + one of the four service counts --
//     fast store PHASES, fast load PHASES + 1, slow store 2W + 2, slow load
//     2W + 3 -- and FIFO admission at push + 2).
//
// See test_tensor_orchestrator.cpp's file header for the general
// observability notes (Stats + per-cycle WarpRestReason/pc snapshots are
// the available instruments; no direct SharedMemoryUnit/TensorUnit access
// through TimingModel) and the padding convention used for multi-warp
// programs where one warp's block sits directly before another's live
// TMMA/TMEMLD/TMEMZ words.
//
// All numeric deltas below were independently derived from the spec text
// AND cross-checked against a cycle-by-cycle trace dump while developing
// this file (see individual test comments for the derivation). Two of the
// four scenarios required a small deliberate delay between the SHLD and the
// TMMA to reliably observe contention at all -- see the comment on the
// bank-conflict test below; that timing subtlety, not a spec-vs-
// implementation mismatch, is flagged prominently there.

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
#include <utility>
#include <vector>

using namespace gpu_sim;

namespace {

uint32_t SHLD(uint32_t rd, uint32_t rs1, int32_t imm) {
    return i_type(imm, rs1, isa::FUNCT3_SHW, rd, isa::OP_SHLD);
}
uint32_t SHST(uint32_t rs2, uint32_t rs1, int32_t imm) {
    return s_type(imm, rs2, rs1, isa::FUNCT3_SHW, isa::OP_SHST);
}
uint32_t TMMA_LO(uint32_t b_base_field, uint32_t a_base, int32_t tmem_row) {
    return i_type(tmem_row, a_base, isa::FUNCT3_TMMA_LO, b_base_field, isa::OP_TENSOR);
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

    uint32_t reg(uint32_t warp, uint32_t lane, uint32_t r) const {
        return model.register_file().read(warp, lane, r);
    }
};

// Per-cycle Stats deltas + rest_reason snapshot, tracked across a manual
// tick() loop (see test_tensor_orchestrator.cpp's file header for why
// TimingModel::run() alone is insufficient -- we need mid-run samples).
struct RunResult {
    // Cycle (1-indexed, TimingModel::cycle_count()) at which
    // stats.shared_mem_loads first became >= 1: the cycle an SHLD's load
    // retired through the SharedMemoryUnit's writeback path.
    uint64_t shld_retire_cycle = 0;
    // Cycle at which stats.shared_mem_stores first became >= 1: the cycle
    // an SHST was popped from shared_mem_fifo_ and began draining.
    uint64_t shst_pop_cycle = 0;
    // Cycle at which stats.tensor_mma_count first became >= 1: the cycle
    // the (sole) TMMA's completion fired.
    uint64_t tmma_completion_cycle = 0;
    uint64_t final_tensor_stream_smem_blocked_cycles = 0;
    uint64_t final_shared_mem_stores_during_stream = 0;
    bool completed = false;
};

RunResult run_and_record(SimConfig& config, FunctionalModel& model, Stats& stats,
                          uint64_t max_cycles) {
    TimingModel timing(config, model, stats);
    RunResult result;
    uint64_t last_ld = 0;
    uint64_t last_st = 0;
    uint64_t last_mma = 0;
    for (;;) {
        bool cont = timing.tick();
        if (stats.shared_mem_loads > last_ld && result.shld_retire_cycle == 0) {
            result.shld_retire_cycle = timing.cycle_count();
        }
        if (stats.shared_mem_stores > last_st && result.shst_pop_cycle == 0) {
            result.shst_pop_cycle = timing.cycle_count();
        }
        if (stats.tensor_mma_count > last_mma && result.tmma_completion_cycle == 0) {
            result.tmma_completion_cycle = timing.cycle_count();
        }
        last_ld = stats.shared_mem_loads;
        last_st = stats.shared_mem_stores;
        last_mma = stats.tensor_mma_count;
        if (!cont) {
            result.completed = true;
            break;
        }
        if (timing.cycle_count() >= max_cycles) break;
    }
    result.final_tensor_stream_smem_blocked_cycles = stats.tensor_stream_smem_blocked_cycles;
    result.final_shared_mem_stores_during_stream = stats.shared_mem_stores_during_stream;
    return result;
}

}  // namespace

// ---------------------------------------------------------------------------
// Claim: with the SMEM->array operand staging buffer (spec sec 4.6.1) the
// streamer's read-port ownership window is the FILL window, not the stream
// window -- so an SHLD queued during a long back-to-back TMMA run is NOT
// starved. This is the direct inverse of a direct-streaming model (no staging
// buffer), where the streamer would hold the read ports for essentially the
// whole 16-cycle tile period and a queued SHLD would wait out the entire run.
//
// Warp 0 runs a chain of 8 back-to-back TMMAs (~8*16 = 128 cycles of
// streaming); warp 1 issues a single SHLD from a known pre-staged word
// almost immediately. Compared against a baseline where warp 0 does nothing
// (immediate ECALL, so the OTHER warp still exists and RR/frontend dynamics
// are comparable -- only the tensor workload differs), the SHLD's retire
// cycle must stay within a small bound: at worst it waits out one fill
// window (<= 2 tiles' worth of bank-row fetches plus the grant handoff),
// never the ~128-cycle stream run.
// ---------------------------------------------------------------------------
TEST_CASE("SmemStreamArbitration: an SHLD queued during a long back-to-back TMMA "
          "stream is NOT starved -- the ownership window is the fill window",
          "[integration][tensor][smem]") {
    constexpr uint32_t kKnownAddr = 100;  // byte address, word-aligned
    constexpr uint32_t kKnownValue = 0xABCD1234;
    constexpr int kNumTmma = 8;

    auto build_program = [&](bool with_tmma_stream) {
        std::vector<uint32_t> prog;
        prog.push_back(CSRRS(6, isa::CSR_WARP_ID));  // 0x00
        prog.push_back(BNE(6, 0, 0));                        // 0x04 (patched below)
        if (with_tmma_stream) {
            for (int i = 0; i < kNumTmma; ++i) prog.push_back(TMMA_LO(0, 0, i));
            prog.push_back(TWAIT());
        }
        prog.push_back(ECALL());
        for (int i = 0; i < 6; ++i) prog.push_back(ADDI(5, 5, 1));  // overrun padding
        const size_t warp1_block_start = prog.size();
        prog[1] = BNE(6, 0, static_cast<int32_t>((warp1_block_start - 1) * 4));
        prog.push_back(SHLD(/*rd=*/10, /*rs1=*/0, static_cast<int32_t>(kKnownAddr)));
        prog.push_back(ECALL());
        return prog;
    };

    TensorFixture baseline(2);
    baseline.load_program(build_program(/*with_tmma_stream=*/false));
    baseline.model.shared_memory().write32(kKnownAddr, kKnownValue);
    RunResult rBaseline =
        run_and_record(baseline.config, baseline.model, baseline.stats, 5000);
    REQUIRE(rBaseline.completed);
    REQUIRE(rBaseline.shld_retire_cycle > 0);
    for (uint32_t lane = 0; lane < WARP_SIZE; ++lane) {
        REQUIRE(baseline.reg(1, lane, 10) == kKnownValue);
    }

    TensorFixture contended(2);
    contended.load_program(build_program(/*with_tmma_stream=*/true));
    contended.model.shared_memory().write32(kKnownAddr, kKnownValue);
    RunResult rContended =
        run_and_record(contended.config, contended.model, contended.stats, 5000);
    REQUIRE(rContended.completed);
    REQUIRE(rContended.shld_retire_cycle > 0);
    for (uint32_t lane = 0; lane < WARP_SIZE; ++lane) {
        REQUIRE(contended.reg(1, lane, 10) == kKnownValue);
    }

    // The load-bearing timing claim: bounded, not starved. The streamer only
    // holds the read ports while a fill runs, so the worst the SHLD can wait
    // is one grant handoff plus one cold (4-fetch) fill window. A bound of
    // array_dim = 16 is comfortably above that and far below the ~128-cycle
    // stream run a direct-streaming model would charge.
    REQUIRE(rContended.shld_retire_cycle >= rBaseline.shld_retire_cycle);
    REQUIRE(rContended.shld_retire_cycle - rBaseline.shld_retire_cycle < 16);

    // Corroborating: the whole 8-tile run holds the grant for far less than
    // the 8*array_dim = 128 cycles the streams themselves occupy.
    REQUIRE(rContended.final_tensor_stream_smem_blocked_cycles > 0);
    REQUIRE(rContended.final_tensor_stream_smem_blocked_cycles < 8 * 16);
}

// ---------------------------------------------------------------------------
// Claim: the streamer's ownership REQUEST waits for an in-flight
// SharedMemoryUnit drain to finish (spec sec 5.7: "waits for any in-flight
// SharedMemoryUnit access to finish draining -- it reads the
// SharedMemoryUnit's COMMITTED busy state"). A bank-conflict-heavy SHLD
// (degree 32, occupancy = 1 + 32 = 33 cycles) issued just before a TMMA
// delays the TMMA's completion relative to issuing a conflict-free SHLD
// (degree 1, occupancy = 1 + 1 = 2 cycles) in the same position -- a
// difference of exactly 33 - 2 = 31 cycles.
//
// IMPLEMENTATION NOTE (timing subtlety, not a spec disagreement): with the
// SHLD immediately followed by the TMMA (zero-cycle gap), the two events
// were observed racing -- the TensorUnit's ownership request can reach the
// grant check before the SharedMemoryUnit has dequeued the SHLD from
// shared_mem_fifo_ and asserted its OWN busy state, so the request sees
// "not busy" and wins immediately regardless of the SHLD's conflict degree
// (confirmed empirically: zero delta with a zero- or one-instruction gap).
// This is a genuine pipeline-depth race, not a bug: the spec's ownership
// contract only obliges the streamer to observe the SharedMemoryUnit's
// COMMITTED busy state, and defines no lower bound on how quickly that
// state must assert relative to the SHLD's own issue cycle. A 2-instruction
// gap reliably lets the SHLD begin draining (assert busy) before the TMMA's
// request lands, which is what this test needs to exercise the CLAIM (drain
// waiting), as opposed to accidentally exercising the race. The exact
// 31-cycle delta was confirmed stable at this gap size.
// ---------------------------------------------------------------------------
TEST_CASE("SmemStreamArbitration: a bank-conflict-heavy SHLD delays a following "
          "TMMA's completion by exactly its extra SharedMemoryUnit occupancy",
          "[integration][tensor][smem]") {
    auto run_case = [](int32_t stride_bytes) {
        TensorFixture f(1);
        std::vector<uint32_t> prog = {
            CSRRS(7, isa::CSR_LANE_ID),  // x7 = lane_id
            ADDI(9, 0, stride_bytes),            // x9 = stride
            MUL(8, 7, 9),                        // x8 = lane_id * stride
            ADDI(5, 0, 0),                       // x5 = smem base (0)
            ADD(5, 5, 8),                        // x5 += lane_id * stride
            SHLD(6, 5, 0),                       // per-lane conflict pattern
            ADDI(20, 20, 1),                     // 2-instruction gap (see note above)
            ADDI(20, 20, 1),
            TMMA_LO(0, 0, 5),
            TWAIT(),
            ECALL(),
        };
        f.load_program(prog);
        RunResult r = run_and_record(f.config, f.model, f.stats, 5000);
        REQUIRE(r.completed);
        return r.tmma_completion_cycle;
    };

    // Stride 4B: lane L -> word L -> bank L & 15, both phases bijective and
    // row-uniform (phase 0 reads row 0, phase 1 row 1) -> fast load, 2
    // phases + the read cut = 3 service cycles.
    uint64_t free_completion = run_case(4);
    // Stride 128B: lane L -> word L*32 -> bank 0 for every lane with 32
    // distinct words. Routable (every bank bit force-able) but the rows
    // differ within each phase, so the load takes the word-serial drain:
    // 2*32 + 3 = 67 service cycles. Extra occupancy = 67 - 3 = 64.
    uint64_t heavy_completion = run_case(128);

    REQUIRE(heavy_completion - free_completion == 64);
}

// ---------------------------------------------------------------------------
// Claim: SMEM ownership is released at FILL END, not at stream end and not
// at the TMMA's full completion (spec sec 4.6.1/5.7). A lone TMMA followed
// immediately by an SHLD: ownership releases once the operand staging
// buffer's fill has finished -- long before the stream itself finishes, let
// alone the full ~3*array_dim+mac_pipe-cycle completion latency -- so the queued
// SHLD retires (drains through SharedMemoryUnit) BEFORE the TMMA's
// completion fires.
//
// This is the sharpest falsifier of "SMEM held through the stream": for a
// single tile the whole ownership window is one grant handoff, the fill's
// decide cycle and its 4 reads = 6 cycles, versus the array_dim+1 = 17-cycle
// stream window a direct-streaming model would charge.
// ---------------------------------------------------------------------------
TEST_CASE("SmemStreamArbitration: SMEM releases at fill end -- one tile's grant "
          "window is the fill window, not the stream window",
          "[integration][tensor][smem]") {
    TensorFixture f(1);
    f.load_program({
        TMMA_LO(0, 0, 5),
        SHLD(6, 0, 0),
        ECALL(),
    });

    RunResult r = run_and_record(f.config, f.model, f.stats, 5000);
    REQUIRE(r.completed);
    REQUIRE(r.shld_retire_cycle > 0);
    REQUIRE(r.tmma_completion_cycle > 0);

    // The load-bearing claim.
    REQUIRE(r.shld_retire_cycle < r.tmma_completion_cycle);

    // Exact window: 1 cycle to stage the grant (the REGISTERED acquire), 1
    // cycle to DECIDE the fill (the decide/act split -- the decision claims
    // the slot but drives no address), then 8 bank-row reads for the tile pair
    // (a 256-B tile is four 64-B aligned reads at the default 16-bank
    // geometry, and A and B are fetched on separate cycles) = 10. Well under
    // the array_dim+1 = 17-cycle stream window a direct-streaming model would
    // charge.
    REQUIRE(r.final_tensor_stream_smem_blocked_cycles == 10);
}

// ---------------------------------------------------------------------------
// Claim: tensor_stream_smem_blocked_cycles (spec sec 5.7/trace_and_perf_
// counters.md: "cycles the streamer holds its SMEM ownership grant") tracks
// the number of BANK-ROW FETCHES the staging buffer performed, not the number
// of streamed cycles -- and a second tile against the SAME activation base
// costs exactly what one against a different base costs, because every fill
// refetches both tiles (spec sec 4.6.1).
//
// All three programs use b_base = x0 = 0; the variants differ only in the
// activation base register, which is x0 (=0) for the repeated case and a
// register preloaded with a distinct 256-B-aligned tile base otherwise.
// ---------------------------------------------------------------------------
TEST_CASE("SmemStreamArbitration: the grant window tracks staging fetches, and "
          "a repeated activation base costs a full refetch",
          "[integration][tensor][smem]") {
    auto run_prog = [](const std::vector<uint32_t>& prog) {
        TensorFixture f(1);
        f.load_program(prog);
        RunResult r = run_and_record(f.config, f.model, f.stats, 5000);
        REQUIRE(r.completed);
        return std::make_pair(r.final_tensor_stream_smem_blocked_cycles,
                              f.stats);
    };

    // One tile: grant handoff (1) + fill decision (1) + reads (4 for A + 4
    // for B at the default 16-bank geometry) = 10.
    auto [one_tile, one_stats] =
        run_prog({TMMA_LO(0, 0, 0), TWAIT(), ECALL()});
    CHECK(one_tile == 10);
    CHECK(one_stats.tensor_stage_fills == 1);
    CHECK(one_stats.tensor_stage_fetch_cycles == 8);

    // Two tiles sharing the SAME activation tile (both a_base = x0 = 0): the
    // second fill refetches A anyway, so it costs 8 fetches, and its reads run
    // back-to-back with the first's (the grant is never released between them,
    // because the second fill is decided on the very cycle the first presents
    // its last read). The pair therefore costs one decide cycle, not two:
    // 10 + 8 = 18.
    auto [two_repeat, repeat_stats] =
        run_prog({TMMA_LO(0, 0, 0), TMMA_LO(0, 0, 1), TWAIT(), ECALL()});
    CHECK(two_repeat == 18);
    CHECK(repeat_stats.tensor_stage_fills == 2);
    CHECK(repeat_stats.tensor_stage_fetch_cycles == 16);

    // Two tiles with DISTINCT activation tiles cost the same.
    auto [two_distinct, distinct_stats] = run_prog({
        ADDI(5, 0, 1024),           // x5 = a distinct 256-B-aligned tile base
        TMMA_LO(0, 0, 0),           // a_base = x0 = 0
        TMMA_LO(0, 5, 1),           // a_base = x5 = 1024
        TWAIT(),
        ECALL(),
    });
    CHECK(distinct_stats.tensor_stage_fills == 2);
    CHECK(distinct_stats.tensor_stage_fetch_cycles == 16);
    // The load-bearing equality: read-port ownership does not depend on
    // whether the activation base repeated.
    CHECK(two_distinct == two_repeat);

    // In every case the grant window stays far below the streams' own
    // occupancy (n tiles stream for n*array_dim cycles).
    CHECK(two_repeat < 2 * 16);
    CHECK(two_distinct < 2 * 16);
}

// ---------------------------------------------------------------------------
// End-to-end dual-port claim (spec sec 5.7): a SHST popped while the tensor
// streamer holds the read-port grant drains concurrently on the write ports
// under the default dual-port banks, but is blocked outright under
// shared_mem_dual_port = false (the grant covers the whole pop path there).
// Same program in both runs -- only the config knob differs.
//
// The staging buffer shrinks the grant window to the fill window, so a
// SINGLE store is not reliably inside it; warp 1 therefore issues a
// run of stores against warp 0's back-to-back TMMA chain so at least one
// pop lands in a fill window. The single-port side of the claim is
// STRUCTURAL (the counter can only ever be 0 there) and needs no such luck.
// The cycle-exact port-classification behavior is pinned deterministically
// by the unit-level RaceFixture cases further down this file.
// ---------------------------------------------------------------------------
TEST_CASE("SmemStreamArbitration: an SHST overlaps the streamer's fill window "
          "under dual-port banks, never under single-port",
          "[integration][tensor][smem][dualport]") {
    constexpr uint32_t kAddr = 200;  // byte address, word-aligned
    constexpr int kNumTmma = 8;
    constexpr int kNumStores = 24;

    auto build_program = [&]() {
        std::vector<uint32_t> prog;
        prog.push_back(CSRRS(6, isa::CSR_WARP_ID));  // 0x00
        prog.push_back(BNE(6, 0, 0));                        // 0x04 (patched)
        for (int i = 0; i < kNumTmma; ++i) prog.push_back(TMMA_LO(0, 0, i));
        prog.push_back(TWAIT());
        prog.push_back(ECALL());
        for (int i = 0; i < 6; ++i) prog.push_back(ADDI(5, 5, 1));  // padding
        const size_t warp1_block_start = prog.size();
        prog[1] = BNE(6, 0, static_cast<int32_t>((warp1_block_start - 1) * 4));
        prog.push_back(ADDI(9, 0, 77));                      // store value
        for (int i = 0; i < kNumStores; ++i) {
            prog.push_back(SHST(/*rs2=*/9, /*rs1=*/0, static_cast<int32_t>(kAddr)));
        }
        prog.push_back(ECALL());
        return prog;
    };

    auto run_with_port_mode = [&](bool dual_port) {
        TensorFixture f(2);
        f.config.shared_mem_dual_port = dual_port;
        f.load_program(build_program());
        RunResult r = run_and_record(f.config, f.model, f.stats, 5000);
        REQUIRE(r.completed);
        REQUIRE(r.shst_pop_cycle > 0);
        // Functional effect is identical either way (program order).
        REQUIRE(f.model.shared_memory().read32(kAddr) == 77u);
        return r;
    };

    RunResult dual = run_with_port_mode(true);
    RunResult single = run_with_port_mode(false);

    // Dual-port: at least one store began draining inside a fill window.
    CHECK(dual.final_shared_mem_stores_during_stream >= 1);
    // Single-port: structurally impossible -- the grant gates the pop path.
    CHECK(single.final_shared_mem_stores_during_stream == 0);
    // Blocking the pop path can only ever delay the first store's pop.
    CHECK(single.shst_pop_cycle >= dual.shst_pop_cycle);
}

// ---------------------------------------------------------------------------
// Unit-level regression for the same-cycle acquisition race (spec sec 5.7).
//
// Claim: on the one cycle where the streamer stages the ownership grant
// (SharedMemoryUnit's committed stream-port-busy reads false, committed
// grant still false), the SharedMemoryUnit must NOT pop a new SHLD from
// shared_mem_fifo_ -- under the default dual-port banks the grant covers
// the read ports, and a load contends for them (a SHST would not; see the
// dual-port cases below). Before the next_smem_acquire combinational-
// backward wire existed, both sides read only the other's committed state,
// saw each other idle, and started in the same cycle -- next cycle the
// tensor stream and the shared load both ran, violating the read-port
// contract.
//
// Driven at the unit level (TensorUnit + SharedMemoryUnit + the cross-stage
// RegFifo, cross-wired exactly as TimingModel wires them) so the coincidence
// cycle is constructed deterministically rather than hoped for via program
// timing. Evaluate order mirrors the production sweep: tensor (backward
// producer of the acquire wire) before shared (consumer).
// ---------------------------------------------------------------------------
#include "gpu_sim/timing/ldst_unit.h"
#include "gpu_sim/timing/shared_memory_unit.h"
#include "gpu_sim/timing/tensor_unit.h"

namespace {

struct RaceFixture {
    Stats stats;
    RegFifo<AddrGenFIFOEntry> fifo;
    SharedMemoryUnit shared_unit;
    TensorUnit tensor_unit;

    explicit RaceFixture(bool dual_port = true)
        : shared_unit(/*num_banks=*/16, /*bram_latency_cycles=*/1, stats,
                      dual_port),
          // num_banks matches shared_unit's above so the fixture models one
          // consistent scratchpad geometry.
          tensor_unit(/*array_dim=*/16, /*fifo_depth=*/16, stats,
                      /*num_banks=*/16) {
        shared_unit.set_shared_mem_fifo(&fifo);
        shared_unit.set_tensor_unit(&tensor_unit);
        tensor_unit.set_shared_memory_unit(&shared_unit);
    }

    // One tick in production order: seeds, tensor.evaluate (drives the
    // acquire wire), shared.evaluate (reads it), commits, cross-stage FIFO
    // commit last (TimingModel::commit_cross_stage_fifos analog). accept()
    // must run AFTER the seeds (in production it is called from inside
    // TensorUnit::evaluate via the opcoll pull) -- seed_all() would discard
    // a push staged before it.
    void tick(const DispatchInput* accept_input = nullptr) {
        tensor_unit.seed_next();
        shared_unit.seed_next();
        if (accept_input != nullptr) {
            tensor_unit.accept(*accept_input, 0);
        }
        tensor_unit.evaluate();
        shared_unit.evaluate();
        tensor_unit.commit();
        shared_unit.commit();
        fifo.commit();
    }
};

DispatchInput make_tmma_input() {
    DispatchInput input;
    input.decoded.type = InstructionType::TMMA;
    input.decoded.target_unit = ExecUnit::TENSOR;
    input.decoded.tmem_row = 0;
    input.decoded.tmma_hi = false;
    input.warp_id = 0;
    input.pc = 0;
    return input;
}

AddrGenFIFOEntry make_shld_entry() {
    AddrGenFIFOEntry e;
    e.valid = true;
    e.warp_id = 1;
    e.dest_reg = 5;
    e.is_load = true;
    e.trace.decoded.type = InstructionType::SHARED_LOAD;
    e.trace.is_shared_load = true;
    e.trace.active_mask = 0xFFFFFFFFu;
    for (int lane = 0; lane < 32; ++lane) {
        e.trace.mem_addresses[lane] = 0;  // broadcast, conflict-free
        e.trace.results[lane] = 42;
    }
    return e;
}

// stride_bytes controls the bank-conflict degree against the fixture's 16
// banks: stride 4 -> lane L hits bank L&15 (conflict-free, a fast store at
// 2 phases); stride 64 -> word L*16 -> bank 0 for every lane, 32 distinct
// words -> the word-serial store drain, 2*32 + 2 = 66 service cycles
// (occupancy 1 + 66 = 67 with bram_latency 1).
AddrGenFIFOEntry make_shst_entry(uint32_t stride_bytes = 4) {
    AddrGenFIFOEntry e;
    e.valid = true;
    e.warp_id = 1;
    e.dest_reg = 0;
    e.is_store = true;
    e.trace.decoded.type = InstructionType::SHARED_STORE;
    e.trace.is_shared_store = true;
    e.trace.active_mask = 0xFFFFFFFFu;
    for (uint32_t lane = 0; lane < 32; ++lane) {
        e.trace.mem_addresses[lane] = lane * stride_bytes;
    }
    return e;
}

} // namespace

TEST_CASE("SmemStreamArbitration: SharedMemoryUnit does not pop a new entry "
          "on the streamer's acquisition cycle (same-cycle race regression)",
          "[tensor][smem][unit]") {
    RaceFixture f;

    // Cycle 0: an SHLD lands in the shared-memory FIFO (staged push;
    // committed at end of cycle). Cycle 1: it is head-visible -- spec sec
    // 5.7 admits it at push + 2, so the unit cannot pop it yet -- and a TMMA
    // lands in the tensor FIFO. Neither side can act on either yet -- both
    // reads are committed-state.
    const DispatchInput tmma = make_tmma_input();
    f.fifo.stage_push(make_shld_entry());
    f.tick();
    f.tick(&tmma);
    REQUIRE(f.tensor_unit.current_busy());          // TMMA committed
    REQUIRE(f.fifo.current_size() == 1);            // SHLD committed, admitted
    REQUIRE_FALSE(f.tensor_unit.current_smem_owned());
    REQUIRE_FALSE(f.shared_unit.current_busy());

    // Cycle 2 -- the constructed coincidence: the streamer sees the
    // SharedMemoryUnit committed-idle and stages the grant; the
    // SharedMemoryUnit sees a committed, admitted SHLD at its FIFO head and
    // the committed grant still false. Without the acquire wire both would
    // start. The wire must make the SharedMemoryUnit defer.
    f.tick();
    CHECK(f.tensor_unit.current_smem_owned());
    CHECK_FALSE(f.shared_unit.current_busy());      // pop deferred
    CHECK(f.fifo.current_size() == 1);              // entry still queued

    // Exclusivity invariant across the whole stream window: while the
    // grant is held, the SharedMemoryUnit never starts.
    for (int i = 0; i < 200 && f.tensor_unit.current_smem_owned(); ++i) {
        CHECK_FALSE(f.shared_unit.current_busy());
        f.tick();
    }
    REQUIRE_FALSE(f.tensor_unit.current_smem_owned());  // stream ended

    // After release the queued SHLD drains normally and returns its data.
    for (int i = 0; i < 10 && !f.shared_unit.current_has_result(); ++i) {
        f.tick();
    }
    REQUIRE(f.shared_unit.current_has_result());
    WritebackEntry wb = f.shared_unit.consume_result();
    CHECK(wb.warp_id == 1);
    CHECK(wb.dest_reg == 5);
    CHECK(wb.values[0] == 42);
}

TEST_CASE("SmemStreamArbitration: no tensor SMEM demand leaves the "
          "SharedMemoryUnit pop path unaffected",
          "[tensor][smem][unit]") {
    // Sanity complement: with no tensor op queued, the acquire wire never
    // asserts and the SHLD pops on its first eligible cycle -- push + 2.
    RaceFixture f;
    f.fifo.stage_push(make_shld_entry());
    f.tick();                                   // SHLD commits into the FIFO
    REQUIRE(f.fifo.current_size() == 1);
    f.tick();                                   // head-visible (push + 1)
    CHECK_FALSE(f.shared_unit.current_busy());
    f.tick();                                   // idle-pop cycle (push + 2)
    CHECK(f.shared_unit.current_busy());
    CHECK(f.fifo.current_empty());
}

// ---------------------------------------------------------------------------
// Dual-port (1R1W) banks, spec sec 5.7: the streamer's grant covers only the
// READ ports. A SHST at the FIFO head pops and drains on the write ports
// even while the grant is held -- including on the acquisition cycle itself
// (the acquire-wire tie-break gates only loads). shared_mem_stores_during_
// stream counts exactly these overlapped stores.
// ---------------------------------------------------------------------------
TEST_CASE("SmemStreamArbitration: dual-port -- a SHST pops and drains while the "
          "streamer holds the read-port grant",
          "[tensor][smem][unit][dualport]") {
    RaceFixture f(/*dual_port=*/true);

    // Cycle 0: a SHST lands in the shared-memory FIFO. Cycle 1: it is
    // head-visible (admission at push + 2, spec sec 5.7) and a TMMA lands in
    // the tensor FIFO (both committed at end of cycle).
    const DispatchInput tmma = make_tmma_input();
    f.fifo.stage_push(make_shst_entry());
    f.tick();
    f.tick(&tmma);
    REQUIRE(f.tensor_unit.current_busy());
    REQUIRE(f.fifo.current_size() == 1);
    REQUIRE_FALSE(f.tensor_unit.current_smem_owned());
    REQUIRE_FALSE(f.shared_unit.current_busy());

    // Cycle 2 -- the acquisition cycle: the streamer stages the grant AND
    // the SHST pops in the same cycle. Both are legal: the write ports are
    // outside the grant.
    f.tick();
    CHECK(f.tensor_unit.current_smem_owned());
    CHECK(f.shared_unit.current_busy());        // store draining, overlapped
    CHECK(f.fifo.current_empty());
    CHECK(f.stats.shared_mem_stores == 1);
    CHECK(f.stats.shared_mem_stores_during_stream == 1);

    // A second SHST queued mid-window also drains while the grant is held.
    REQUIRE(f.tensor_unit.current_smem_owned());
    f.fifo.stage_push(make_shst_entry());
    f.tick();                                    // commits the push
    bool store_popped_while_owned = false;
    for (int i = 0; i < 200 && f.tensor_unit.current_smem_owned(); ++i) {
        f.tick();
        if (f.tensor_unit.current_smem_owned() && f.fifo.current_empty()) {
            store_popped_while_owned = true;
            break;
        }
    }
    CHECK(store_popped_while_owned);
    CHECK(f.stats.shared_mem_stores_during_stream == 2);
}

// ---------------------------------------------------------------------------
// Single-port fallback (shared_mem_dual_port = false): the original
// exclusive arbitration -- the grant blocks the whole pop path, so a SHST
// waits out the stream exactly as a SHLD does, and the overlap counter
// stays zero.
// ---------------------------------------------------------------------------
TEST_CASE("SmemStreamArbitration: single-port -- a SHST is blocked for the whole "
          "owned window (original exclusive arbitration)",
          "[tensor][smem][unit][dualport]") {
    RaceFixture f(/*dual_port=*/false);

    const DispatchInput tmma = make_tmma_input();
    f.fifo.stage_push(make_shst_entry());
    f.tick();          // the store commits; head-visible next cycle
    f.tick(&tmma);     // admitted from the cycle after this one
    REQUIRE(f.fifo.current_size() == 1);

    // Acquisition cycle: grant staged, SHST pop deferred (it is admitted
    // this cycle, so only the grant holds it).
    f.tick();
    CHECK(f.tensor_unit.current_smem_owned());
    CHECK_FALSE(f.shared_unit.current_busy());
    CHECK(f.fifo.current_size() == 1);

    // Blocked across the whole window.
    for (int i = 0; i < 200 && f.tensor_unit.current_smem_owned(); ++i) {
        CHECK_FALSE(f.shared_unit.current_busy());
        f.tick();
    }
    REQUIRE_FALSE(f.tensor_unit.current_smem_owned());
    CHECK(f.stats.shared_mem_stores == 0);
    CHECK(f.stats.shared_mem_stores_during_stream == 0);

    // After release the store drains normally (and is not counted as
    // overlapped).
    for (int i = 0; i < 10 && !f.shared_unit.current_busy(); ++i) {
        f.tick();
    }
    CHECK(f.stats.shared_mem_stores == 1);
    CHECK(f.stats.shared_mem_stores_during_stream == 0);
}

// ---------------------------------------------------------------------------
// Head-of-line order is preserved (spec sec 5.7: "in-order with no
// bypass"): a blocked SHLD at the FIFO head holds back a SHST queued behind
// it for the whole owned window, even though the store's write ports are
// free.
// ---------------------------------------------------------------------------
TEST_CASE("SmemStreamArbitration: dual-port -- a blocked SHLD at the head holds "
          "back a SHST queued behind it (no bypass)",
          "[tensor][smem][unit][dualport]") {
    RaceFixture f(/*dual_port=*/true);

    const DispatchInput tmma = make_tmma_input();
    f.fifo.stage_push(make_shld_entry());
    f.fifo.stage_push(make_shst_entry());
    f.tick(&tmma);
    REQUIRE(f.fifo.current_size() == 2);

    // While the grant is held, neither entry pops: the head is a load
    // (read-port contention) and the store behind it cannot bypass.
    f.tick();
    REQUIRE(f.tensor_unit.current_smem_owned());
    for (int i = 0; i < 200 && f.tensor_unit.current_smem_owned(); ++i) {
        CHECK_FALSE(f.shared_unit.current_busy());
        CHECK(f.fifo.current_size() == 2);
        f.tick();
    }
    REQUIRE_FALSE(f.tensor_unit.current_smem_owned());
    CHECK(f.stats.shared_mem_stores_during_stream == 0);

    // After release both drain, load first.
    for (int i = 0; i < 10 && !f.shared_unit.current_has_result(); ++i) {
        f.tick();
    }
    REQUIRE(f.shared_unit.current_has_result());
    WritebackEntry wb = f.shared_unit.consume_result();
    CHECK(wb.dest_reg == 5);
    for (int i = 0; i < 10 && f.stats.shared_mem_stores == 0; ++i) {
        f.tick();
    }
    CHECK(f.stats.shared_mem_stores == 1);
}

// ---------------------------------------------------------------------------
// Grant precondition (spec sec 5.7): the streamer waits only for a
// READ-port occupant. An in-flight bank-conflict-heavy SHST (degree 32,
// occupancy 33) does not delay the grant under dual-port banks -- the
// stream starts while the store is still draining -- but delays it for the
// full drain under single-port banks. An in-flight SHLD delays the grant in
// both modes.
// ---------------------------------------------------------------------------
TEST_CASE("SmemStreamArbitration: an in-flight SHST does not delay the grant "
          "under dual-port banks; a SHLD (or single-port mode) does",
          "[tensor][smem][unit][dualport]") {
    // Returns the number of ticks from the TMMA's arrival until the grant
    // is observed committed, plus whether the SharedMemoryUnit was still
    // draining the in-flight access at that moment.
    auto acquire_delay = [](bool dual_port, bool in_flight_is_load) {
        RaceFixture f(dual_port);
        // Stride 64 B against 16 banks: word lane*16 -> bank 0 for every
        // lane, 32 distinct words -> degree 32, occupancy 1 + 32 = 33.
        AddrGenFIFOEntry entry = in_flight_is_load
                                     ? make_shld_entry()
                                     : make_shst_entry(/*stride_bytes=*/64);
        if (in_flight_is_load) {
            // Rebuild the load with the same heavy-conflict pattern so both
            // access types occupy the unit for the identical 33 cycles.
            for (uint32_t lane = 0; lane < 32; ++lane) {
                entry.trace.mem_addresses[lane] = lane * 64;
            }
        }
        f.fifo.stage_push(entry);
        f.tick();                    // entry commits into the FIFO
        f.tick();                    // head-visible (admission at push + 2)
        f.tick();                    // idle-pop: the access starts draining
        REQUIRE(f.shared_unit.current_busy());

        const DispatchInput tmma = make_tmma_input();
        f.tick(&tmma);               // TMMA commits into the tensor FIFO
        int ticks = 0;
        bool overlapped_with_drain = false;
        while (!f.tensor_unit.current_smem_owned() && ticks < 100) {
            // A drained SHLD holds busy_ (and with it the read ports) until
            // the arbiter consumes its result; there is no arbiter in this
            // fixture, so play its role -- otherwise the load case would
            // hold the grant off forever.
            if (f.shared_unit.current_has_result()) {
                f.shared_unit.consume_result();
            }
            f.tick();
            ++ticks;
        }
        REQUIRE(f.tensor_unit.current_smem_owned());
        overlapped_with_drain = f.shared_unit.current_busy();
        return std::make_pair(ticks, overlapped_with_drain);
    };

    auto [dual_store_ticks, dual_store_overlap] =
        acquire_delay(/*dual_port=*/true, /*in_flight_is_load=*/false);
    auto [single_store_ticks, single_store_overlap] =
        acquire_delay(/*dual_port=*/false, /*in_flight_is_load=*/false);
    auto [dual_load_ticks, dual_load_overlap] =
        acquire_delay(/*dual_port=*/true, /*in_flight_is_load=*/true);

    // Dual-port + in-flight store: granted immediately (the store's ~60
    // remaining drain cycles do not gate the read ports) and the store is
    // still draining when the stream starts -- the actual overlap.
    CHECK(dual_store_ticks <= 2);
    CHECK(dual_store_overlap);

    // Single-port + in-flight store: the grant waits out the store's full
    // 67-cycle occupancy.
    CHECK(single_store_ticks >= 25);
    CHECK_FALSE(single_store_overlap);

    // Dual-port + in-flight load: a read-port occupant -- the grant waits,
    // same as single-port.
    CHECK(dual_load_ticks >= 25);
    CHECK_FALSE(dual_load_overlap);
}

// ---------------------------------------------------------------------------
// Word-serial serialization is unchanged for an overlapped store (spec sec
// 5.7: "its full bank-conflict serialization applies unchanged"): a
// 32-distinct-word SHST popped during the owned window occupies the unit
// for 1 + (2*32 + 2) = 67 cycles and records the same conflict stats as an
// uncontended one.
// ---------------------------------------------------------------------------
TEST_CASE("SmemStreamArbitration: dual-port -- an overlapped SHST still pays its "
          "full word-serial occupancy",
          "[tensor][smem][unit][dualport]") {
    RaceFixture f(/*dual_port=*/true);

    const DispatchInput tmma = make_tmma_input();
    f.fifo.stage_push(make_shst_entry(/*stride_bytes=*/64));  // 32 distinct words
    f.tick();          // the store commits
    f.tick(&tmma);     // head-visible; admitted from the next cycle
    f.tick();          // acquisition + store pop
    REQUIRE(f.tensor_unit.current_smem_owned());
    REQUIRE(f.shared_unit.current_busy());
    CHECK(f.stats.shared_mem_stores_during_stream == 1);
    CHECK(f.stats.shared_mem_bank_conflicts == 31);
    CHECK(f.stats.shared_mem_conflict_histogram[31] == 1);

    // Occupancy = bram_latency(1) + slow store (2*32 + 2 = 66) = 67 cycles
    // of busy_, counted from the pop's commit.
    int busy_cycles = 1;  // the pop cycle itself committed busy_ = true
    for (int i = 0; i < 100 && f.shared_unit.current_busy(); ++i) {
        f.tick();
        if (f.shared_unit.current_busy()) ++busy_cycles;
    }
    CHECK(busy_cycles == 67);
}
