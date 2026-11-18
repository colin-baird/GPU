// Instruction-latency tests for the synchronous-pipeline machine.
//
// Two concerns:
//  1. Each execution pipeline (ALU / MULTIPLY / TLOOKUP / DIVIDE) retires its
//     writeback at the documented latency. Latency is measured end-to-end
//     through the full TimingModel as (writeback-commit cycle - the unit's
//     stamped issue_cycle), then cross-checked against the scheduler's binding
//     issue-to-writeback offset helper.
//  2. Writeback contention: when a variable-latency load preempts a
//     fixed-latency unit for the single writeback port, the arbiter's
//     combinational-backward stall freezes the unit, so its writeback — and
//     therefore its observed issue->writeback latency — slips by exactly one
//     cycle per preemption.

#include "catch.hpp"

#include "gpu_sim/config.h"
#include "gpu_sim/decoder.h"
#include "gpu_sim/functional/functional_model.h"
#include "gpu_sim/isa.h"
#include "gpu_sim/stats.h"
#include "gpu_sim/timing/alu_unit.h"
#include "gpu_sim/timing/branch_predictor.h"
#include "gpu_sim/timing/branch_shadow_tracker.h"
#include "gpu_sim/timing/divide_unit.h"
#include "gpu_sim/timing/multiply_unit.h"
#include "gpu_sim/timing/scoreboard.h"
#include "gpu_sim/timing/timing_model.h"
#include "gpu_sim/timing/sfu_unit.h"
#include "gpu_sim/timing/writeback_arbiter.h"
#include "queued_writeback_source.h"
#include "rv32_encode.h"

#include <functional>
#include <set>
#include <vector>

using namespace gpu_sim;

namespace {

// --- minimal RV32IM + custom-extension encoders. The core positional encoders
// (i/r/b_type) come from rv32_encode.h; the encode_* wrappers layer on top. ---

uint32_t encode_addi(uint32_t rd, uint32_t rs1, int32_t imm) {
    return i_type(imm, rs1, isa::FUNCT3_ADD_SUB, rd, isa::OP_ALU_I);
}
uint32_t encode_mul(uint32_t rd, uint32_t rs1, uint32_t rs2) {
    return r_type(isa::FUNCT7_MULDIV, rs2, rs1, isa::FUNCT3_MUL, rd, isa::OP_ALU_R);
}
uint32_t encode_div(uint32_t rd, uint32_t rs1, uint32_t rs2) {
    return r_type(isa::FUNCT7_MULDIV, rs2, rs1, isa::FUNCT3_DIV, rd, isa::OP_ALU_R);
}
// LUI rd, imm20 — loads imm20 into the upper 20 bits (rd = imm20 << 12). Used
// below to set a divide DIVIDEND register to a precise value with a known
// most-significant-bit index, since ADDI's 12-bit immediate cannot reach the
// high bits the divisor-independent divide latency formula keys off.
uint32_t encode_lui(uint32_t rd, uint32_t imm20) {
    return (imm20 << 12) | (rd << 7) | isa::OP_LUI;
}
uint32_t encode_tlookup(uint32_t rd, uint32_t rs1, int32_t imm) {
    return i_type(imm, rs1, 0, rd, isa::OP_TLOOKUP);
}
uint32_t encode_lw(uint32_t rd, uint32_t rs1, int32_t imm) {
    return i_type(imm, rs1, isa::FUNCT3_LW, rd, isa::OP_LOAD);
}
uint32_t encode_tmemrd(uint32_t rd, int32_t tmem_row) {
    // TMEMRD rd, imm12(tmem_row): a real GPRF destination, no GPRF sources
    // (num_src_regs==0). Runs on the ALU (spec §4.6) like an ordinary fixed-
    // latency op -- the MOV_A2G-on-ALU precedent.
    return i_type(tmem_row, 0, isa::FUNCT3_TMEMRD, rd, isa::OP_TENSOR);
}
uint32_t encode_ecall() {
    return i_type(0, 0, 0, 0, isa::OP_SYSTEM);
}

// External-memory latency used by run_and_capture's config — referenced by the
// load-latency lower bound below.
constexpr uint32_t kProbeMemoryLatency = 10;

// The single writeback observed for a probe program, the cycle the arbiter
// committed it, and the total operand-collection cycles consumed by the run
// (Stats::operand_collector_busy_cycles — incremented once per cycle the
// operand collector evaluates an instruction, including the trailing ECALL).
struct WbObservation {
    bool seen = false;
    uint64_t commit_cycle = 0;
    WritebackEntry entry{};
    uint64_t operand_collect_cycles = 0;
};

// Run `program` on a fresh single-warp TimingModel and capture the (expected
// unique) committed writeback to register `dest_reg`.
WbObservation run_and_capture(const std::vector<uint32_t>& program,
                              uint32_t dest_reg,
                              uint32_t multiply_pipeline_stages = kMulPipelineStages,
                              uint32_t num_multiply_lanes = kNumMultiplyLanes) {
    SimConfig config;
    config.num_warps = 1;
    config.start_pc = 0;
    config.instruction_buffer_depth = 2;
    config.multiply_pipeline_stages = multiply_pipeline_stages;
    config.num_multiply_lanes = num_multiply_lanes;
    config.external_memory_latency_cycles = kProbeMemoryLatency;

    FunctionalModel model(config);
    for (size_t i = 0; i < program.size(); ++i) {
        model.instruction_memory().write(static_cast<uint32_t>(i), program[i]);
    }
    model.init_kernel(config);

    Stats stats;
    TimingModel timing(config, model, stats);

    WbObservation obs;
    for (uint32_t i = 0; i < 500; ++i) {
        const bool keep_going = timing.tick();
        const auto& wb = timing.current_committed_writeback();
        if (wb.has_value() && wb->dest_reg == dest_reg) {
            obs.seen = true;
            obs.commit_cycle = timing.cycle_count();
            obs.entry = *wb;
        }
        if (!keep_going) {
            break;
        }
    }
    obs.operand_collect_cycles = stats.operand_collector_busy_cycles;
    return obs;
}

}  // namespace

TEST_CASE("Instruction latency: fixed-latency pipelines match writeback offsets",
          "[timing][latency]") {
    // A unit's issue -> writeback offset (spec §4.7) is anchored at the issue
    // stage's ELIGIBILITY evaluation cycle, while `WritebackEntry.issue_cycle`
    // is stamped where the unit ACCEPTS the op -- `kIssuePathEdges` REGISTERED
    // edges later (evaluate -> select -> act -> operand collect -> unit
    // accept, spec §4.3). The offset is therefore the measured execute latency
    // plus that fixed front-pipeline transit.
    constexpr uint32_t kFrontPipelineTransit = kIssuePathEdges;

    const SimConfig defaults;  // multiply_pipeline_stages default (3)

    struct Case {
        const char* name;
        uint32_t raw;
        ExecUnit unit;
        uint32_t expected_exec_latency;  // unit-accept -> writeback-commit
    };
    // DIVIDE is omitted from this fixed-offset table: spec §4.6/§4.7 make its
    // measured writeback latency data-dependent (the early-out drains its
    // completion slot opportunistically), so the latency+transit identity used
    // for the fixed units does NOT apply to it. The divide still RESERVES a
    // worst-case bitmap slot at issue + (kDivideWorstCompute + 7) — the
    // worst-case K+2 compute occupancy of the 8-group narrow schedule (the
    // face and operand-SELECT cycles included) plus the PUSH completion
    // stage, carried back to the evaluation cycle across the issue path,
    // exercised in the divide-specific block below —
    // but a data-dependent op cannot be pinned to a single fixed offset here.
    // Its latency is exercised separately below.
    const std::vector<Case> cases = {
        {"ALU/ADDI",  encode_addi(5, 0, 7),    ExecUnit::ALU,
         /*4-stage ALU pipe (EX0/EX1/EX2/EX3, spec sec 4.6) + the REGISTERED
           unit->arbiter edge*/ 4},
        {"MULTIPLY",  encode_mul(5, 1, 2),     ExecUnit::MULTIPLY,
         /*pipeline depth + the (groups-1) lane-drain tail (spec sec 4.4)*/
         defaults.multiply_pipeline_stages +
             (compute_multiply_drain_groups(defaults.num_multiply_lanes) - 1)},
        {"TLOOKUP",   encode_tlookup(5, 1, 0), ExecUnit::SFU, compute_sfu_occupancy(kNumSfuLanes)},
    };

    uint64_t prev_latency = 0;
    for (const auto& c : cases) {
        CAPTURE(c.name);
        const WbObservation obs = run_and_capture({c.raw, encode_ecall()},
                                                  /*dest_reg=*/5);
        REQUIRE(obs.seen);
        REQUIRE(obs.entry.source_unit == c.unit);

        const uint64_t latency = obs.commit_cycle - obs.entry.issue_cycle;
        REQUIRE(latency == c.expected_exec_latency);

        // Cross-check the measured latency against the scheduler's binding
        // writeback-slot offset — the value the issue gate reserves against
        // and that the arbiter asserts (count_fixed_with_result()<=1).
        const uint32_t offset = compute_issue_to_writeback_offset(
            c.unit, defaults.multiply_pipeline_stages,
            defaults.num_multiply_lanes);
        REQUIRE(offset == latency + kFrontPipelineTransit);

        // Distinct pipelines, here strictly increasing latency in table order.
        REQUIRE(latency > prev_latency);
        prev_latency = latency;
    }

    // DIVIDE reserves a WORST-CASE writeback slot at issue +
    // (kDivideWorstCompute + 7) so it never preempts a fixed unit; the
    // early-finished result drains OPPORTUNISTICALLY from the completion slot
    // into an idle writeback cycle. In this single-warp/idle-port probe the
    // opportunistic drain lands at the earliest cycle the slot is occupied.
    // That is K + 3, not K: the compute occupancy is the accept/face cycle,
    // the operand SELECT cycle, and the K group-schedule cycles (per-group
    // INIT + iterations + FIXUP, summed over the 8 lane-groups — all active
    // here, every lane sharing the dividend), and the finished rank then
    // traverses the single-cycle PUSH completion stage (spec §4.6) before
    // the slot load is staged, so the
    // MEASURED latency is K + 3. Under the divisor-independent formula (spec
    // §4.6) the per-group count is msb(|dividend|)+1, so K depends ONLY on
    // the dividend — the default 0/0 program would be a K = 24 divide. We set
    // the dividend EXPLICITLY and pin two deterministic points. The
    // reserved-slot offset is the largest fixed offset
    // (= kDivideWorstCompute + 7, the worst-case K+2 occupancy plus the PUSH
    // stage, measured from the evaluation cycle):
    REQUIRE(compute_issue_to_writeback_offset(
                ExecUnit::DIVIDE, defaults.multiply_pipeline_stages,
                defaults.num_multiply_lanes) ==
            kDivideWorstCompute + 7);

    // (a) Mid-value dividend pins the actual formula (not just the clamp
    //     ceiling): ADDI x1, x0, 100 -> dividend 100, msb(100)=6 -> 7
    //     iterations per group, K = 8*(7+2) = 72, and the face, SELECT and
    //     PUSH cycles make the measured latency 75. The divisor (x2 = 0, default) is
    //     irrelevant. This case would fail if latency depended on the divisor
    //     instead of the dividend's msb, and fails under a 0-cycle stub.
    {
        const WbObservation div_obs = run_and_capture(
            {encode_addi(1, 0, 100), encode_div(5, 1, 2), encode_ecall()},
            /*dest_reg=*/5);
        REQUIRE(div_obs.seen);
        REQUIRE(div_obs.entry.source_unit == ExecUnit::DIVIDE);
        const uint64_t div_latency =
            div_obs.commit_cycle - div_obs.entry.issue_cycle;
        // msb(100)=6 -> 7 iterations per group -> K = 8*(7+2) = 72, + the
        // face and SELECT cycles + the PUSH stage.
        REQUIRE(div_latency == kDivideLaneGroups * (7 + 2) + 3);
        REQUIRE(div_latency != 0 + kFrontPipelineTransit);  // off the fixed schedule
    }

    // (b) A 32-significant-bit dividend hits the per-group clamp ceiling:
    //     LUI x1, 0x80000 -> x1 = 0x80000000. Signed DIV uses |dividend|;
    //     |0x80000000| msb=31 -> 32 iterations per group ->
    //     K = kDivideWorstCompute = 272. Divisor x2 = 0 ignored (no special
    //     case). At the ceiling the opportunistic drain and the reserved slot
    //     coincide in the unit's own timeline: K = worst leaves no slack,
    //     which is why this endpoint measures kDivideWorstCompute + 3 while
    //     the reserved-slot offset above (anchored at the evaluation cycle,
    //     kIssuePathEdges earlier) is kDivideWorstCompute + 7.
    {
        const WbObservation div_obs = run_and_capture(
            {encode_lui(1, 0x80000u), encode_div(5, 1, 2), encode_ecall()},
            /*dest_reg=*/5);
        REQUIRE(div_obs.seen);
        REQUIRE(div_obs.entry.source_unit == ExecUnit::DIVIDE);
        const uint64_t div_latency =
            div_obs.commit_cycle - div_obs.entry.issue_cycle;
        // msb(0x80000000)=31 -> 32 iters per group -> K = 272, + the face
        // and SELECT cycles + the PUSH stage.
        REQUIRE(div_latency == kDivideWorstCompute + 3);
        REQUIRE(div_latency != 0 + kFrontPipelineTransit);  // off the fixed schedule
    }
}

TEST_CASE("Instruction latency: configured multiply depth changes writeback offset",
          "[timing][latency]") {
    constexpr uint32_t kConfiguredMulStages = 5;
    const WbObservation obs = run_and_capture(
        {encode_mul(5, 1, 2), encode_ecall()}, /*dest_reg=*/5,
        kConfiguredMulStages);
    REQUIRE(obs.seen);
    REQUIRE(obs.entry.source_unit == ExecUnit::MULTIPLY);

    const uint64_t latency = obs.commit_cycle - obs.entry.issue_cycle;
    REQUIRE(latency == kConfiguredMulStages +
            (compute_multiply_drain_groups(kNumMultiplyLanes) - 1));

    // The offset is anchored at the evaluation cycle, the stamped
    // issue_cycle at the unit accept: `kIssuePathEdges` registered edges apart
    // (spec §4.3).
    constexpr uint32_t kFrontPipelineTransit = kIssuePathEdges;
    const uint32_t runtime_offset = compute_issue_to_writeback_offset(
        ExecUnit::MULTIPLY, kConfiguredMulStages, kNumMultiplyLanes);
    REQUIRE(runtime_offset == latency + kFrontPipelineTransit);
    REQUIRE(runtime_offset !=
            kIssueToWritebackOffset[exec_unit_index(ExecUnit::MULTIPLY)]);
}

TEST_CASE("Instruction latency: configured multiply lane count changes writeback offset",
          "[timing][latency]") {
    // num_multiply_lanes (spec sec 4.4) sets the lane-drain tail: a warp
    // drains through the multiply front end in ceil(WARP_SIZE/lanes) groups,
    // and the last group's results complete (groups - 1) cycles after a
    // warp-wide unit's would. A warp-wide configuration (lanes == 32) has no
    // tail — a fully-pipelined latency — and the default narrow
    // unit adds exactly (groups - 1).
    constexpr uint32_t kWarpWideLanes = 32;
    const WbObservation wide = run_and_capture(
        {encode_mul(5, 1, 2), encode_ecall()}, /*dest_reg=*/5,
        kMulPipelineStages, kWarpWideLanes);
    REQUIRE(wide.seen);
    REQUIRE(wide.entry.source_unit == ExecUnit::MULTIPLY);
    const uint64_t wide_latency = wide.commit_cycle - wide.entry.issue_cycle;
    REQUIRE(wide_latency == kMulPipelineStages);

    const WbObservation narrow = run_and_capture(
        {encode_mul(5, 1, 2), encode_ecall()}, /*dest_reg=*/5,
        kMulPipelineStages, kNumMultiplyLanes);
    REQUIRE(narrow.seen);
    const uint64_t narrow_latency =
        narrow.commit_cycle - narrow.entry.issue_cycle;
    REQUIRE(narrow_latency ==
            wide_latency + (compute_multiply_drain_groups(kNumMultiplyLanes) - 1));

    // Back-to-back MULs to independent registers issue spaced by the drain
    // group count — the scheduler's multiply_iteration_latency_ countdown
    // (spec sec 4.3), the same single-front-end-slot spacing as LDST addr-gen.
    const WbObservation second = run_and_capture(
        {encode_mul(5, 1, 2), encode_mul(6, 1, 2), encode_ecall()},
        /*dest_reg=*/6, kMulPipelineStages, kNumMultiplyLanes);
    const WbObservation first = run_and_capture(
        {encode_mul(5, 1, 2), encode_mul(6, 1, 2), encode_ecall()},
        /*dest_reg=*/5, kMulPipelineStages, kNumMultiplyLanes);
    REQUIRE(first.seen);
    REQUIRE(second.seen);
    REQUIRE(second.entry.issue_cycle - first.entry.issue_cycle ==
            compute_multiply_drain_groups(kNumMultiplyLanes));
}

TEST_CASE("Instruction latency: issue and operand-collection cycles are accounted for",
          "[timing][latency]") {
    // The test above folds the issue path into the `kIssuePathEdges` constant.
    // This case opens that constant up and confirms the front-end cycles are
    // genuinely spent where expected:
    //
    //   front_span := issue_to_writeback_offset - (committed - issue_cycle)
    //              == kIssueStageRanks  (the issue stage's REGISTERED ranks)
    //               + operand-collection cycles  (measured, not assumed)
    //
    // The operand-collection cycles are read directly from
    // Stats::operand_collector_busy_cycles. The issue stage is three
    // REGISTERED ranks deep — eligibility, selection, action (spec §4.3) — so
    // a candidate judged at cycle E reaches the dispatch face at E+3 and the
    // unit accepts at E+4; the stage's contribution is that fixed rank count,
    // isolated here as (front_span - operand-collection cycles).
    constexpr uint64_t kIssueStageRanks = kIssuePathEdges - 1;

    // A program of just [ECALL] isolates the trailing ECALL's own one-cycle
    // operand-collection occupancy, which is subtracted from every
    // [target, ECALL] program's total below.
    const WbObservation ecall_only = run_and_capture({encode_ecall()}, /*dest=*/5);
    REQUIRE(ecall_only.operand_collect_cycles == 1);
    const uint64_t ecall_opcoll = ecall_only.operand_collect_cycles;

    struct Case {
        const char* name;
        uint32_t raw;
        ExecUnit unit;
        uint64_t expected_operand_collect_cycles;
    };
    // DIVIDE is excluded: the front-span decomposition below relies on a fixed
    // execute latency (offset - exec_span = kIssueStageRanks + opcoll cycles).
    // DIVIDE does reserve a worst-case writeback offset of
    // kDivideWorstCompute + 7 (= 279), but its actual execute latency is
    // data-dependent (the radix-2 early-out over sequential lane-groups), so
    // the fixed front-span
    // identity does not apply to it. Its operand-collection cost is the same
    // 1 cycle as the other 2-operand ops; the variable execute latency and
    // the reserved-slot drain are covered elsewhere.
    //
    // TMEMRD (spec §2.2.1/§4.6) retires as an ordinary ALU-path source with a
    // normal writeback-bitmap reservation (offset 8, identical to ADDI) --
    // spent exactly ONE operand-collection cycle (it has no GPRF sources at
    // all, num_src_regs==0).
    const std::vector<Case> cases = {
        {"ALU/ADDI", encode_addi(5, 0, 7),    ExecUnit::ALU,      1},
        {"MULTIPLY", encode_mul(5, 1, 2),     ExecUnit::MULTIPLY, 1},
        {"TLOOKUP",  encode_tlookup(5, 1, 0), ExecUnit::SFU,  1},
        {"TMEMRD",   encode_tmemrd(5, 0),     ExecUnit::ALU,      1},
    };

    for (const auto& c : cases) {
        CAPTURE(c.name);
        const WbObservation obs = run_and_capture({c.raw, encode_ecall()},
                                                  /*dest_reg=*/5);
        REQUIRE(obs.seen);

        // (1) Operand-collection cycles, measured directly.
        const uint64_t operand_collect =
            obs.operand_collect_cycles - ecall_opcoll;
        REQUIRE(operand_collect == c.expected_operand_collect_cycles);

        // (2) Decompose the front pipeline: issue->writeback offset minus the
        // measured unit-accept->writeback span is the evaluate->unit-accept
        // span, which must equal the issue stage's registered ranks plus the
        // measured opcoll cycles.
        const uint32_t offset =
            compute_issue_to_writeback_offset(c.unit);
        const uint64_t exec_span = obs.commit_cycle - obs.entry.issue_cycle;
        REQUIRE(offset > exec_span);
        const uint64_t front_span = offset - exec_span;
        REQUIRE(front_span == kIssueStageRanks + operand_collect);

        // (3) The issue stage itself is exactly three cycles — the ELIG,
        // SELECT and ACT ranks (spec §4.3) — isolated from the opcoll span.
        REQUIRE(front_span - operand_collect == kIssueStageRanks);
    }

    // (4) End-to-end punchline (timing claim T3): TENSOR (TMMA/TMEMLD/TMEMZ)
    // is entirely off-arbiter and reserves NO GPRF writeback-bitmap slot at
    // all -- its issue->writeback offset is 0 (spec §4.6.1/§4.7; its
    // completion timing is governed by the tensor orchestrator, not a
    // reserved-slot offset).
    REQUIRE(compute_issue_to_writeback_offset(ExecUnit::TENSOR) == 0);
    REQUIRE(compute_issue_to_writeback_offset(ExecUnit::MULTIPLY) ==
            kMulPipelineStages + kIssuePathEdges +
            (compute_multiply_drain_groups(kNumMultiplyLanes) - 1));
}

TEST_CASE("Instruction latency: the load pipeline is variable and exceeds the memory latency",
          "[timing][latency]") {
    // A first-touch load misses the L1 and traverses
    // coalescing -> cache -> external memory -> gather buffer -> arbiter, so
    // its issue->writeback latency is variable and necessarily exceeds both a
    // fixed-latency ALU op and the external-memory latency itself.
    const WbObservation load =
        run_and_capture({encode_lw(5, 0, 0), encode_ecall()}, /*dest_reg=*/5);
    REQUIRE(load.seen);

    const uint64_t load_latency = load.commit_cycle - load.entry.issue_cycle;
    REQUIRE(load_latency >= kProbeMemoryLatency);
    REQUIRE(load_latency > 4);  // strictly longer than the 4-stage ALU pipeline
}

TEST_CASE("Instruction latency: consecutive LDST issues are spaced by the addr-gen countdown",
          "[timing][latency][ldst]") {
    // Spec §4.3 ("Per-unit structural-hazard countdown"): "LDST uses this
    // countdown for the runtime addr-gen occupancy": its address-generation
    // select rank holds exactly one op and LdStUnit::accept() overwrites it
    // unconditionally, so consecutive LDST issues must be spaced. §5.1 sets
    // the ACCEPT CADENCE at BEATS = ceil(WARP_SIZE / num_ldst_units), the beat
    // walk: the drain cycle that follows the walk runs in a rank of its own,
    // so the successor is accepted on the predecessor's drain cycle and the
    // two walks overlap by that one cycle. With the default num_ldst_units = 8
    // and WARP_SIZE = 32 the spacing is ceil(32/8) = 4 cycles.
    //
    // This runs two INDEPENDENT loads back-to-back (distinct destination
    // registers, no RAW/WAW, both sourced from the always-ready x0, distinct
    // cache lines) through the full TimingModel and measures the spacing
    // between their issues via the issue_cycle stamped on each load's committed
    // writeback. That stamp is the LdStUnit accept cycle (ldst_unit.cpp:
    // pe.issue_cycle = cycle); both loads traverse the identical
    // `kIssuePathEdges` REGISTERED evaluate->select->act->opcoll->unit front
    // pipeline, so the DIFFERENCE of the two
    // accept cycles equals the difference of the two scheduler-issue cycles —
    // exactly the addr-gen spacing. Nothing else can widen it here: the
    // gather/coalescing serialization happens downstream at COALESCING time
    // (§5.4), not at issue, and the 4-deep addr_gen_fifo (config default) never
    // fills with only two loads in flight, so the FIFO-occupancy gate cannot
    // fire — the sole issue-side gate is the addr-gen spacing countdown.
    //
    // NOT oracle-carried: the functional model pre-populates both destination
    // registers regardless of timing, so a value-only check would pass even
    // with the spacing gate deleted. The binding assertion is the ISSUE spacing
    // and its stall attribution — if unit_busy_[LDST] were never armed (gate
    // removed) or the addr-gen stage completed in 0 cycles, the second load
    // would issue one cycle after the first (spacing 1) and the stall counters
    // would read 0, failing every REQUIRE below.
    struct TwoLoad {
        bool seen5 = false;
        bool seen6 = false;
        WritebackEntry e5{};
        WritebackEntry e6{};
        uint64_t warp_stall_unit_busy = 0;      // Stats::warp_stall_unit_busy[0]
        uint64_t ldst_unit_busy_stall = 0;      // ...[ExecUnit::LDST]
    };

    auto run_two_loads = [](uint32_t num_ldst_units) -> TwoLoad {
        SimConfig config;
        config.num_warps = 1;
        config.start_pc = 0;
        config.instruction_buffer_depth = 3;
        config.external_memory_latency_cycles = kProbeMemoryLatency;
        config.num_ldst_units = num_ldst_units;

        // Two loads to DISTINCT lines (offset 0 and 64 from base x0), distinct
        // dests x5/x6, followed by ECALL.
        const std::vector<uint32_t> program = {
            encode_lw(5, 0, 0), encode_lw(6, 0, 64), encode_ecall()};

        FunctionalModel model(config);
        for (size_t i = 0; i < program.size(); ++i) {
            model.instruction_memory().write(static_cast<uint32_t>(i),
                                             program[i]);
        }
        model.init_kernel(config);

        Stats stats;
        TimingModel timing(config, model, stats);

        TwoLoad out;
        for (uint32_t i = 0; i < 500; ++i) {
            const bool keep_going = timing.tick();
            const auto& wb = timing.current_committed_writeback();
            if (wb.has_value()) {
                if (wb->dest_reg == 5) { out.seen5 = true; out.e5 = *wb; }
                if (wb->dest_reg == 6) { out.seen6 = true; out.e6 = *wb; }
            }
            if (!keep_going) {
                break;
            }
        }
        out.warp_stall_unit_busy = stats.warp_stall_unit_busy[0];
        out.ldst_unit_busy_stall =
            stats.scheduler_unit_busy_stall_cycles[exec_unit_index(ExecUnit::LDST)];
        return out;
    };

    SECTION("default num_ldst_units = 8 -> spacing 4") {
        const TwoLoad d = run_two_loads(8);

        // (d) Both loads must actually retire. A clobbered addr-gen slot (the
        //     failure mode the spacing prevents) would silently drop the second
        //     load, so it would never commit a writeback and seen6 would be
        //     false.
        REQUIRE(d.seen5);
        REQUIRE(d.seen6);
        REQUIRE(d.e5.source_unit == ExecUnit::LDST);
        REQUIRE(d.e6.source_unit == ExecUnit::LDST);

        // (a) The second load issues exactly ceil(32/8) = 4 cycles after the
        //     first — the addr-gen accept cadence, expressed as the difference
        //     of the two stamped accept cycles (equal to the scheduler-issue
        //     spacing; see the block comment).
        const uint64_t spacing = d.e6.issue_cycle - d.e5.issue_cycle;
        REQUIRE(spacing == 4u);
        // Formula, not literal: the beat walk.
        REQUIRE(spacing == (WARP_SIZE + 8u - 1u) / 8u);

        // (b) Stall attribution: the second load is blocked on cycles T+1..T+3
        //     (spacing - 1 = 3 cycles) and is charged to the LDST unit-busy
        //     counter each of those cycles. Nothing else stalls on unit-busy
        //     here, so the two counters agree exactly.
        REQUIRE(d.ldst_unit_busy_stall == 3u);
        REQUIRE(d.warp_stall_unit_busy == 3u);
    }

    SECTION("adversarial: num_ldst_units = 16 -> spacing shrinks to 2") {
        // (c) The spacing follows ceil(WARP_SIZE / num_ldst_units), not a
        //     hardcoded 4. Doubling the AGU count halves the walk to
        //     ceil(32/16) = 2 beats, so the spacing and the stall window shrink
        //     to 2 and 1. This section fails if the countdown were pinned to a
        //     constant, or if the drain rank were charged to the accept
        //     cadence.
        const TwoLoad w = run_two_loads(16);

        REQUIRE(w.seen5);
        REQUIRE(w.seen6);

        const uint64_t spacing = w.e6.issue_cycle - w.e5.issue_cycle;
        REQUIRE(spacing == 2u);
        REQUIRE(spacing == (WARP_SIZE + 16u - 1u) / 16u);
        REQUIRE(w.ldst_unit_busy_stall == 1u);  // spacing - 1
        REQUIRE(w.warp_stall_unit_busy == 1u);
    }
}

TEST_CASE("Writeback contention: load preemption extends a fixed-latency op's latency",
          "[timing][latency][contention]") {
    // Component-level: an ALUUnit and a variable-latency load source share one
    // writeback arbiter. When both present a result the same cycle the load
    // wins and the arbiter raises the stall equation. The stall is REGISTERED
    // (spec sec 4.7): the freeze lands on the NEXT cycle, and the preempted
    // result rides the unit's SKID rank so the port schedule is exactly what an
    // immediate freeze would have produced — the op's writeback slips by one
    // cycle per preempted cycle, no more and no less.
    //
    // frozen_cycles is asserted equal to preempted_cycles: one frozen edge per
    // arbitration event is the registration relation itself.

    struct Measurement {
        uint64_t latency = 0;
        uint64_t preempted_cycles = 0;
        uint64_t frozen_cycles = 0;
    };

    // Build a fresh ALU+arbiter, accept one ADDI x5 at issue cycle 0, and
    // inject `num_loads` contending loads on cycles 4..(3+num_loads) — the
    // first cycle the 4-stage pipe's committed result is visible to the
    // arbiter. Returns the ALU op's measured issue->writeback latency and the
    // preemption count.
    auto measure = [](int num_loads) -> Measurement {
        Stats stats;
        Scoreboard scoreboard;
        WritebackArbiter arbiter(scoreboard, stats);
        ALUUnit alu(stats);
        QueuedWritebackSource load(ExecUnit::LDST);
        arbiter.add_source(&alu);
        arbiter.add_source(&load);
        alu.set_writeback_arbiter(&arbiter);  // commit() self-gates on the stall

        // Pre-mark the ALU op's destination pending so the arbiter's
        // clear_pending() on retirement is well-formed.
        scoreboard.seed_next();
        scoreboard.set_pending(0, 5);
        scoreboard.commit();

        // The ALU accepts ADDI x5 at issue cycle 0 (opcoll_ is null in this
        // isolated harness, so the unit is driven through accept() directly).
        DispatchInput in;
        in.decoded = Decoder::decode(encode_addi(5, 0, 1));
        in.warp_id = 0;
        in.pc = 0;
        in.trace.warp_id = 0;
        in.trace.pc = 0;
        in.trace.decoded = in.decoded;
        in.trace.results.fill(0);
        const uint64_t issue_cycle = 0;
        alu.accept(in, issue_cycle);

        Measurement m;
        bool retired = false;
        for (uint64_t cycle = 0; cycle < 64 && !retired; ++cycle) {
            // Inject one contending load per cycle for cycles
            // 4..(3+num_loads).
            if (cycle >= 4 && cycle <= 3 + static_cast<uint64_t>(num_loads)) {
                WritebackEntry le;
                le.valid = true;
                le.warp_id = 0;
                le.dest_reg = 0;  // x0 destination: no scoreboard interaction
                le.source_unit = ExecUnit::LDST;
                load.enqueue(le);
            }
            // Evaluate sweep order: the arbiter is sequenced first so its
            // combinational-backward stall is visible to the ALU's commit().
            alu.seed_next();
            scoreboard.seed_next();
            arbiter.evaluate();
            alu.evaluate();
            arbiter.commit();
            alu.commit();  // self-gated on this cycle's registered-stall sample
            scoreboard.commit();

            const auto& wb = arbiter.current_committed_entry();
            if (wb.has_value() && wb->source_unit == ExecUnit::ALU) {
                m.latency = cycle - issue_cycle;
                retired = true;
            }
        }
        REQUIRE(retired);
        m.preempted_cycles = stats.fixed_writeback_preempted_cycles;
        m.frozen_cycles = stats.writeback_frozen_cycles;
        return m;
    };

    // Baseline: no contention — the ALU op retires at its 4-stage pipeline
    // latency (EX0/EX1/EX2/EX3, spec sec 4.6).
    const Measurement baseline = measure(0);
    REQUIRE(baseline.preempted_cycles == 0);
    REQUIRE(baseline.frozen_cycles == 0);
    REQUIRE(baseline.latency == 4);

    // One preempting load: the writeback slips exactly one cycle. The freeze
    // lands on the retirement cycle itself — the port keeps working through it,
    // and the held result is presented from the ALU's skid rank.
    const Measurement one = measure(1);
    REQUIRE(one.preempted_cycles == 1);
    REQUIRE(one.frozen_cycles == 1);
    REQUIRE(one.latency == baseline.latency + 1);

    // Two consecutive preempting loads: the writeback slips two cycles — the
    // stall count is reflected one-for-one in the instruction's latency.
    const Measurement two = measure(2);
    REQUIRE(two.preempted_cycles == 2);
    REQUIRE(two.frozen_cycles == 2);
    REQUIRE(two.latency == baseline.latency + 2);
}

// ---------------------------------------------------------------------------
// Writeback-stall freeze: carry-forward idempotence for the iterative /
// pipelined units, and once-only branch side-effects.
//
// The "Writeback contention" case above pins the ALU corner (a held pipelined
// result slips by exactly the stall count). These cases extend that to the
// units the ALU case cannot reach:
//   (a) DIVIDE / TLOOKUP countdowns and the MULTIPLY pipeline deque — genuine
//       multi-cycle carry-forward — frozen MID-FLIGHT (not at the result
//       stage) across a >=2-cycle writeback stall. The seed_next()/commit()
//       discipline must leave the carry-forward state untouched per stall
//       cycle, so the op retires exactly `stall_count` cycles late.
//   (b) A branch resolving on a FROZEN cycle must fire its redirect /
//       predictor-update / tracker-clear / Stats side-effects EXACTLY ONCE
//       even though its evaluate() re-runs each held cycle, and must fire them
//       on the FIRST cycle the op is presented (the dedup keys off the
//       arbiter's registered was-frozen-last-cycle rank, one rank BEHIND the
//       freeze the unit itself consumes).
//
// The stall is REGISTERED (spec sec 4.7): a preempting load at cycle N raises
// the equation at N and freezes the domain at N+1. The harness below therefore
// takes the set of PREEMPT cycles and asserts, every cycle, that the freeze the
// units consume is exactly the previous cycle's equation.
// ---------------------------------------------------------------------------

namespace {

uint32_t encode_beq(uint32_t rs1, uint32_t rs2, int32_t offset) {
    return b_type(offset, rs2, rs1, isa::FUNCT3_BEQ, isa::OP_BRANCH);
}

struct FreezeOutcome {
    uint64_t retire_latency = 0;  // cycles from accept (cycle 0) to retirement
    uint64_t preempted = 0;       // Stats::fixed_writeback_preempted_cycles
};

// Drive a fixed-latency unit `dut` through a WritebackArbiter shared with a
// fixed-latency stall trigger and a variable-latency load. On each cycle in
// `preempt_cycles` an external arbitration event is forced: the trigger (a
// fixed unit) and a load both present a result, the load wins on priority, and
// the trigger is preempted — raising the stall equation. Because the stall is
// REGISTERED, the freeze that holds EVERY freeze-domain member (`dut`
// included) lands on the FOLLOWING cycle; the harness asserts exactly that
// relation every cycle, so a mis-registered stall fails here rather than
// silently shifting a downstream expectation. `do_accept` issues the op into
// `dut` on cycle 0; it runs AFTER dut.seed_next() so the iterative units'
// seed_all() (current_ -> next_ copy) does not clobber it.
// `probe(cycle, frozen)` runs after each commit for carry-forward inspection.
FreezeOutcome run_with_external_freeze(
    ExecutionUnit& dut, Stats& stats,
    const std::function<void(WritebackArbiter*)>& wire_arbiter,
    const std::function<void()>& do_accept,
    const std::set<uint64_t>& preempt_cycles,
    const std::function<void(uint64_t, bool)>& probe) {
    Scoreboard scoreboard;
    WritebackArbiter arbiter(scoreboard, stats);
    QueuedWritebackSource trigger(ExecUnit::ALU);  // fixed-latency: preempted
    QueuedWritebackSource load(ExecUnit::LDST);    // variable-latency: wins
    arbiter.add_source(&dut);
    arbiter.add_source(&trigger);
    arbiter.add_source(&load);
    wire_arbiter(&arbiter);  // dut.set_writeback_arbiter(&arbiter)

    // Pre-mark the retiring destinations pending so the arbiter's
    // clear_pending() on retirement is well-formed (dut -> x5, trigger -> x6).
    scoreboard.seed_next();
    scoreboard.set_pending(0, 5);
    scoreboard.set_pending(0, 6);
    scoreboard.commit();

    bool trigger_armed = false;
    FreezeOutcome out;
    bool retired = false;
    for (uint64_t cycle = 0; cycle < kDivideWorstCompute + 48 && !retired; ++cycle) {
        dut.seed_next();
        if (cycle == 0) do_accept();
        scoreboard.seed_next();

        if (preempt_cycles.count(cycle) > 0) {
            if (!trigger_armed) {
                // The trigger's result persists until consumed: it loses every
                // cycle the load takes the port (held), then wins and is
                // consumed on the first cycle the load is absent — well before
                // `dut` completes, so the two never collide on the bitmap.
                WritebackEntry te;
                te.valid = true;
                te.warp_id = 0;
                te.dest_reg = 6;
                te.source_unit = ExecUnit::ALU;
                trigger.enqueue(te);
                trigger_armed = true;
            }
            WritebackEntry le;
            le.valid = true;
            le.warp_id = 0;
            le.dest_reg = 0;  // x0: no scoreboard interaction
            le.source_unit = ExecUnit::LDST;
            load.enqueue(le);
        }

        // The freeze this cycle is the arbiter's REGISTERED rank: read it at
        // the top of the cycle, exactly as every freeze-domain member does.
        // It must equal the previous cycle's equation and nothing else.
        const bool frozen = arbiter.current_writeback_stalled();
        CAPTURE(cycle);
        REQUIRE(frozen == (cycle > 0 && preempt_cycles.count(cycle - 1) > 0));

        arbiter.evaluate();
        dut.evaluate();
        arbiter.commit();
        dut.commit();  // self-gated on this cycle's registered-stall sample
        scoreboard.commit();

        if (probe) probe(cycle, frozen);

        const auto& wb = arbiter.current_committed_entry();
        if (wb.has_value() && wb->source_unit == dut.get_type()) {
            out.retire_latency = cycle;  // accept was at cycle 0
            retired = true;
        }
    }
    REQUIRE(retired);
    out.preempted = stats.fixed_writeback_preempted_cycles;
    return out;
}

}  // namespace

TEST_CASE("Writeback stall: iterative-unit countdown is frozen, not advanced",
          "[timing][latency][contention]") {
    // DIVIDE and TLOOKUP carry a single busy flag + countdown. A freeze
    // mid-countdown must hold the countdown exactly where it was: the gated
    // commit() drops that cycle's decrement, so the op retires later by exactly
    // the number of FROZEN cycles and its measured countdown does not move
    // while frozen.
    //
    // The equation fires on cycles 5 and 6; the registered stall therefore
    // freezes cycles 6 and 7 (spec sec 4.7). The countdown must be unchanged
    // across 6 and 7 and resume on 8 — probe indices that a same-cycle
    // (unregistered) freeze would fail.
    const std::set<uint64_t> preempt = {5, 6};  // -> frozen cycles 6 and 7
    const uint32_t kFirstFrozen = 6;

    SECTION("DIVIDE") {
        Stats stats;
        DivideUnit dut(stats);
        DispatchInput in;
        in.decoded = Decoder::decode(encode_div(5, 1, 2));
        in.warp_id = 0;
        in.pc = 0;
        in.trace.results.fill(0xD1D1);
        // Divisor-independent formula (spec §4.6): the per-group iteration
        // count is msb(|dividend|)+1, so it must be driven by div_dividend.
        // Pin the worst case so the freeze lands mid-countdown: signed DIV of
        // dividend 0x80000000 -> |.| msb 31 -> 32 per group ->
        // K = kDivideWorstCompute = 272.
        in.trace.div_dividend.fill(0x80000000u);

        std::vector<uint32_t> cyc_remaining(kFirstFrozen + 3, 0);
        const FreezeOutcome out = run_with_external_freeze(
            dut, stats,
            [&](WritebackArbiter* a) { dut.set_writeback_arbiter(a); },
            [&]() { dut.accept(in, /*cycle=*/0); }, preempt,
            [&](uint64_t cycle, bool /*frozen*/) {
                if (cycle < cyc_remaining.size()) {
                    cyc_remaining[cycle] = dut.current_cycles_remaining();
                }
            });

        // Retires exactly two cycles later than the un-stalled latency. With
        // no freeze the K = 272 group-schedule cycles plus the face and
        // SELECT cycles plus the single-cycle PUSH completion stage put the
        // result in the completion slot at kDivideWorstCompute + 3, where
        // the idle port drains it; the two frozen cycles push that to
        // kDivideWorstCompute + 5.
        CHECK(out.preempted == 2u);
        CHECK(out.retire_latency == kDivideWorstCompute + 5);
        // The countdown does not move across the two frozen cycles (6, 7), then
        // resumes (decrements by one) on the first cycle after the freeze (8).
        // The cycle the equation first fired (5) is NOT frozen — it still
        // decrements — which is the assertion a same-cycle freeze would fail.
        CHECK(cyc_remaining[kFirstFrozen - 1] == cyc_remaining[kFirstFrozen - 2] - 1);
        CHECK(cyc_remaining[kFirstFrozen] == cyc_remaining[kFirstFrozen - 1]);
        CHECK(cyc_remaining[kFirstFrozen + 1] == cyc_remaining[kFirstFrozen - 1]);
        CHECK(cyc_remaining[kFirstFrozen + 2] == cyc_remaining[kFirstFrozen - 1] - 1);
    }

    SECTION("TLOOKUP") {
        Stats stats;
        SfuUnit dut(stats);
        DispatchInput in;
        in.decoded = Decoder::decode(encode_tlookup(5, 1, 0));
        in.warp_id = 0;
        in.pc = 0;
        in.trace.results.fill(0x7711);

        std::vector<uint32_t> cyc_remaining(kFirstFrozen + 3, 0);
        const FreezeOutcome out = run_with_external_freeze(
            dut, stats,
            [&](WritebackArbiter* a) { dut.set_writeback_arbiter(a); },
            [&]() { dut.accept(in, /*cycle=*/0); }, preempt,
            [&](uint64_t cycle, bool /*frozen*/) {
                if (cycle < cyc_remaining.size()) {
                    cyc_remaining[cycle] = dut.current_cycles_remaining();
                }
            });

        CHECK(out.preempted == 2u);
        CHECK(out.retire_latency == compute_sfu_occupancy(kNumSfuLanes) + 2);
        CHECK(cyc_remaining[kFirstFrozen - 1] == cyc_remaining[kFirstFrozen - 2] - 1);
        CHECK(cyc_remaining[kFirstFrozen] == cyc_remaining[kFirstFrozen - 1]);
        CHECK(cyc_remaining[kFirstFrozen + 1] == cyc_remaining[kFirstFrozen - 1]);
        CHECK(cyc_remaining[kFirstFrozen + 2] == cyc_remaining[kFirstFrozen - 1] - 1);

        // Stat accounting is gated on the registered writeback stall
        // (SfuUnit::commit early-returns on a frozen cycle): the two frozen
        // cycles must NOT be
        // counted. busy_cycles therefore equals the occupancy (24), not the
        // occupancy + 2 frozen cycles, and the op is counted exactly once. This
        // fails if the stats were bumped in evaluate()/accept() instead of the
        // gated commit(), or if the freeze re-counted the re-evaluated cycles.
        CHECK(stats.sfu_stats.busy_cycles == compute_sfu_occupancy(kNumSfuLanes));
        CHECK(stats.sfu_stats.instructions == 1u);
    }
}

TEST_CASE("Writeback stall: multiply pipeline deque is frozen, not drained",
          "[timing][latency][contention]") {
    // MULTIPLY carries an in-flight pipeline deque. A freeze while an op is
    // mid-pipeline must not advance or drain the deque: occupancy stays put
    // across the frozen cycles and the op surfaces exactly frozen-count cycles
    // late. Use a 6-deep pipeline so the freeze lands well before the head
    // reaches the result stage. The equation fires on cycles 2 and 3, so the
    // registered stall freezes cycles 3 and 4.
    constexpr uint32_t kStages = 6;
    const std::set<uint64_t> preempt = {2, 3};  // -> frozen cycles 3 and 4

    Stats stats;
    // Warp-wide lanes (32): zero lane-drain tail, so the freeze window and
    // the kStages + 2 retire expectation stay aligned with the annotations.
    MultiplyUnit dut(kStages, stats, /*num_lanes=*/32);
    DispatchInput in;
    in.decoded = Decoder::decode(encode_mul(5, 1, 2));
    in.warp_id = 0;
    in.pc = 0;
    in.trace.results.fill(0x9999);

    std::vector<uint32_t> occupancy(6, 0);
    const FreezeOutcome out = run_with_external_freeze(
        dut, stats,
        [&](WritebackArbiter* a) { dut.set_writeback_arbiter(a); },
        [&]() { dut.accept(in, /*cycle=*/0); }, preempt,
        [&](uint64_t cycle, bool /*frozen*/) {
            if (cycle < occupancy.size()) {
                occupancy[cycle] = dut.pipeline_occupancy();
            }
        });

    CHECK(out.preempted == 2u);
    CHECK(out.retire_latency == kStages + 2);
    // The single in-flight op stays resident across both frozen cycles (3, 4):
    // the deque neither advances a pop nor shifts the head out.
    CHECK(occupancy[3] == 1u);
    CHECK(occupancy[4] == 1u);
}

namespace {

// Counts predictor updates so the once-only side-effect can be asserted
// directly (in addition to the Stats counters).
class CountingBranchPredictor : public BranchPredictor {
public:
    BranchPrediction predict(uint32_t, uint32_t) const override {
        return BranchPrediction{};
    }
    void update(uint32_t, const DecodedInstruction&, const BranchPrediction&,
                bool, uint32_t) override {
        ++updates;
    }
    int updates = 0;
};

// Build a conditional-branch DispatchInput. `predicted_taken` vs
// `actual_taken` (with the same target) controls whether it mispredicts.
DispatchInput make_branch_input(bool predicted_taken, bool actual_taken,
                                uint32_t pc, uint32_t target) {
    DispatchInput in;
    in.decoded = Decoder::decode(encode_beq(0, 0, 8));  // has_rd == false
    in.warp_id = 0;
    in.pc = pc;
    in.trace.warp_id = 0;
    in.trace.pc = pc;
    in.trace.is_branch = true;
    in.trace.branch_taken = actual_taken;
    in.trace.branch_target = target;
    in.prediction.is_control_flow = true;
    in.prediction.predicted_taken = predicted_taken;
    in.prediction.predicted_target = target;
    return in;
}

}  // namespace

TEST_CASE("Writeback stall: a branch resolving across a freeze fires side-effects "
          "once, on the FIRST held cycle",
          "[timing][latency][contention][branch]") {
    // A conditional branch presents no writeback result, so it never reserves
    // the port — but its EX3 resolve re-runs every cycle the op is held by an
    // (externally driven) freeze. The dedup keyed on the arbiter's REGISTERED
    // was-frozen-last-cycle rank must collapse those repeats to a single set of
    // observable side-effects, AND must place that single set on the FIRST
    // cycle the op is presented.
    //
    // Schedule (spec sec 4.7 — the equation at N freezes N+1):
    //   cycle 0  accept the branch     -> EX0
    //   cycle 1  EX1
    //   cycle 2  EX2; a load preempts the trigger -> equation fires
    //   cycle 3  FROZEN; EX3 resolve runs for the first time -> side-effects
    //            fire here. A load preempts the trigger again -> equation fires
    //   cycle 4  FROZEN; EX3 re-runs -> must be suppressed
    //   cycle 5  thawed; the held pipe advances, EX3 re-runs one last time from
    //            the still-committed EX2 slot -> must be suppressed
    //
    // The `redirect_cycle == 3` assertion is the load-bearing one: a dedup
    // keyed on the freeze the unit itself consumes (rather than the rank behind
    // it) would fire on cycle 5, the LAST cycle of the hold, and a dedup that
    // did not fire at all would leave redirect_cycles at 0. A dedup that was
    // removed entirely would report three redirect cycles.
    constexpr uint32_t kPc = 0x40;
    constexpr uint32_t kTarget = 0x100;
    // Preempt on cycles 2 and 3 -> the domain is frozen on cycles 3 and 4.
    const std::set<uint64_t> preempt = {2, 3};
    constexpr uint64_t kResolveCycle = 3;

    auto run = [&](bool predicted_taken, bool actual_taken, int& redirect_cycles,
                   int& redirect_cycle, int& resolve_cycles,
                   RedirectRequest& last_redirect,
                   Stats& stats, CountingBranchPredictor& predictor,
                   BranchShadowTracker& tracker) {
        Scoreboard scoreboard;
        WritebackArbiter arbiter(scoreboard, stats);
        ALUUnit alu(stats);
        // A non-ALU fixed unit supplies the result that the load preempts, so
        // the freeze is driven independently of the branch (which has no
        // result). MULTIPLY-typed avoids any ALU-vs-ALU ambiguity.
        QueuedWritebackSource trigger(ExecUnit::MULTIPLY);
        QueuedWritebackSource load(ExecUnit::LDST);
        arbiter.add_source(&alu);
        arbiter.add_source(&trigger);
        arbiter.add_source(&load);
        alu.set_writeback_arbiter(&arbiter);
        alu.set_branch_predictor(&predictor);
        alu.set_branch_tracker(&tracker);

        // The branch is in flight while the tracker marks the warp shadowed.
        tracker.seed_next();
        tracker.note_branch_issued(0);
        tracker.commit();

        const DispatchInput branch =
            make_branch_input(predicted_taken, actual_taken, kPc, kTarget);

        bool trigger_armed = false;
        redirect_cycles = 0;
        redirect_cycle = -1;
        resolve_cycles = 0;
        for (uint64_t cycle = 0; cycle < 7; ++cycle) {
            // Committed EX3 occupancy at the top of the cycle: counts how many
            // times the resolve logic actually re-ran on this op. Without it,
            // "fires once" could be satisfied by an op that only ever reached
            // EX3 once — the dedup would be untested.
            if (alu.pending_input() != nullptr) ++resolve_cycles;
            alu.seed_next();
            if (cycle == 0) {
                alu.accept(branch, cycle);
            }
            tracker.seed_next();
            scoreboard.seed_next();

            if (preempt.count(cycle) > 0) {
                if (!trigger_armed) {
                    WritebackEntry te;
                    te.valid = true;
                    te.warp_id = 0;
                    te.dest_reg = 6;
                    te.source_unit = ExecUnit::MULTIPLY;
                    trigger.enqueue(te);
                    trigger_armed = true;
                }
                WritebackEntry le;
                le.valid = true;
                le.warp_id = 0;
                le.dest_reg = 0;
                le.source_unit = ExecUnit::LDST;
                load.enqueue(le);
            }

            // The freeze the units consume is the previous cycle's equation.
            CAPTURE(cycle);
            REQUIRE(arbiter.current_writeback_stalled() ==
                    (cycle > 0 && preempt.count(cycle - 1) > 0));

            arbiter.evaluate();
            alu.evaluate();
            if (alu.next_redirect().valid) {
                ++redirect_cycles;
                redirect_cycle = static_cast<int>(cycle);
                last_redirect = alu.next_redirect();
            }
            arbiter.commit();
            alu.commit();
            tracker.commit();
            scoreboard.commit();
        }
    };

    SECTION("misprediction asserts the redirect exactly once, on the first held cycle") {
        Stats stats;
        CountingBranchPredictor predictor;
        BranchShadowTracker tracker;
        int redirect_cycles = 0;
        int redirect_cycle = -1;
        int resolve_cycles = 0;
        RedirectRequest last_redirect;
        // predicted not-taken, actually taken -> mispredict.
        run(/*predicted_taken=*/false, /*actual_taken=*/true, redirect_cycles,
            redirect_cycle, resolve_cycles, last_redirect, stats, predictor,
            tracker);

        // The op sat in EX3 for three cycles (3 frozen, 4 frozen, 5 thawed):
        // the resolve logic genuinely re-ran, so the once-only claim below is
        // about the dedup and not about a single-shot evaluation.
        CHECK(resolve_cycles == 3);
        CHECK(redirect_cycles == 1);                 // asserted on one cycle only
        CHECK(redirect_cycle == static_cast<int>(kResolveCycle));  // the FIRST held cycle
        CHECK(last_redirect.valid);
        CHECK(last_redirect.warp_id == 0u);
        CHECK(last_redirect.target_pc == kTarget);
        CHECK(stats.branch_predictions == 1u);       // resolution counted once
        CHECK(stats.branch_mispredictions == 1u);
        CHECK(stats.branch_flushes == 1u);
        CHECK(predictor.updates == 1);               // predictor updated once
        // The two frozen cycles skipped the ALU's gated commit(), so the EX3
        // occupancy they re-evaluated was not re-counted either.
        CHECK(stats.alu_stats.instructions == 1u);
        // Two equation cycles, two frozen cycles: the registration relation.
        CHECK(stats.fixed_writeback_preempted_cycles == 2u);
        CHECK(stats.writeback_frozen_cycles == 2u);
    }

    SECTION("correct prediction clears the shadow exactly once, no redirect") {
        Stats stats;
        CountingBranchPredictor predictor;
        BranchShadowTracker tracker;
        int redirect_cycles = 0;
        int redirect_cycle = -1;
        int resolve_cycles = 0;
        RedirectRequest last_redirect;
        // predicted not-taken, actually not-taken -> correct.
        run(/*predicted_taken=*/false, /*actual_taken=*/false, redirect_cycles,
            redirect_cycle, resolve_cycles, last_redirect, stats, predictor,
            tracker);

        CHECK(resolve_cycles == 3);                  // resolve re-ran three times
        CHECK(redirect_cycles == 0);                 // no redirect on a hit
        CHECK(stats.branch_predictions == 1u);       // resolution counted once
        CHECK(stats.branch_mispredictions == 0u);
        CHECK(predictor.updates == 1);               // predictor updated once
        CHECK_FALSE(tracker.current_in_flight(0));   // shadow cleared
        CHECK(stats.alu_stats.instructions == 1u);
    }
}
