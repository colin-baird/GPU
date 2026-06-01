// Adversarial tests for the decoupled VDOT8 accumulator register file and the
// dedicated ACCUM execution unit.
//
// VDOT8 accumulation lives in a dedicated 16-entry per-lane accumulator file
// (spec §2.2, §2.2.1, §7.1, §8) with two move instructions (MOV_G2A / MOV_A2G)
// and a SECOND independent accumulator writeback port (§4.7). As of the
// MULTIPLY→MULTIPLY+ACCUM split, VDOT8 AND MOV_G2A both run on the dedicated
// AccumUnit (ExecUnit::ACCUM), the sole fixed-latency accumulator-file writer;
// MULTIPLY is GPRF-MUL-only and the ALU is GPRF-only (MOV_A2G still rides the
// ALU as an ordinary GPRF writeback). The parallel accumulator writeback bitmap
// is gone: the single-latency ACCUM unit plus the one-op-per-cycle scheduler
// make an accum-port collision impossible. This file targets the TIMING claims;
// functional value correctness is oracle-carried by the functional model.
//
// Claim map:
//   T1  VDOT8 operand-collect == 1 cycle.                    [operand_collector]
//   T2  Two independent-index VDOT8s issue back-to-back.     [warp_scheduler]
//   T3  VDOT8/MOV_G2A retire on the ACCUM unit at MUL depth. [accum_unit]
//   T3b VDOT8 accum-destined on the ACCUM port; MUL is not.  [accum_unit]
//   T4  Same-index VDOT8 RAW stalls at issue.                [scoreboard+sched]
//   T5  MOV_G2A WAW stalls while acc[i] pending.             [scoreboard+sched]
//   T6  MOV_A2G RAW stalls; sets GPRF rd pending.            [scoreboard+sched]
//   T7  accum/GPRF pending arrays are independent.           [scoreboard]
//   T8  ACCUM accum + GPRF writeback retire same cycle.      [writeback bypass]
//   T9  stall-held accum drains exactly once.                [arbiter]
//   T10 VDOT8 reserves NO GPRF writeback-bitmap slot.        [warp_scheduler]

#include "catch.hpp"

#include "gpu_sim/config.h"
#include "gpu_sim/decoder.h"
#include "gpu_sim/functional/functional_model.h"
#include "gpu_sim/isa.h"
#include "gpu_sim/stats.h"
#include "gpu_sim/timing/accum_unit.h"
#include "gpu_sim/timing/alu_unit.h"
#include "gpu_sim/timing/branch_shadow_tracker.h"
#include "gpu_sim/timing/ldst_unit.h"
#include "gpu_sim/timing/multiply_unit.h"
#include "gpu_sim/timing/operand_collector.h"
#include "gpu_sim/timing/reg.h"
#include "gpu_sim/timing/scoreboard.h"
#include "gpu_sim/timing/shared_memory_unit.h"
#include "gpu_sim/timing/warp_scheduler.h"
#include "gpu_sim/timing/writeback_arbiter.h"

#include <memory>
#include <vector>

using namespace gpu_sim;

namespace {

// ---- encoders --------------------------------------------------------------

uint32_t r_type(uint32_t funct7, uint32_t rs2, uint32_t rs1, uint32_t funct3,
                uint32_t rd, uint32_t opcode) {
    return (funct7 << 25) | (rs2 << 20) | (rs1 << 15) | (funct3 << 12) |
           (rd << 7) | opcode;
}
uint32_t encode_vdot8(uint32_t rd, uint32_t rs1, uint32_t rs2) {
    return r_type(isa::FUNCT7_VDOT8, rs2, rs1, 0x0, rd, isa::OP_VDOT8);
}
uint32_t encode_mov_g2a(uint32_t rd, uint32_t rs1) {
    return r_type(isa::FUNCT7_MOV_G2A, 0, rs1, 0x0, rd, isa::OP_VDOT8);
}
uint32_t encode_mov_a2g(uint32_t rd, uint32_t rs1) {
    return r_type(isa::FUNCT7_MOV_A2G, 0, rs1, 0x0, rd, isa::OP_VDOT8);
}
uint32_t encode_mul(uint32_t rd, uint32_t rs1, uint32_t rs2) {
    return r_type(isa::FUNCT7_MULDIV, rs2, rs1, isa::FUNCT3_MUL, rd, isa::OP_ALU_R);
}
uint32_t encode_addi(uint32_t rd, uint32_t rs1, int32_t imm) {
    return (static_cast<uint32_t>(imm & 0xFFF) << 20) | (rs1 << 15) |
           (isa::FUNCT3_ADD_SUB << 12) | (rd << 7) | isa::OP_ALU_I;
}

IssueOutput make_issue(uint32_t raw, uint32_t warp_id = 0, uint32_t pc = 0) {
    IssueOutput out;
    out.decoded = Decoder::decode(raw);
    out.warp_id = warp_id;
    out.pc = pc;
    out.trace.warp_id = warp_id;
    out.trace.pc = pc;
    out.trace.decoded = out.decoded;
    out.trace.results.fill(0);
    return out;
}

DispatchInput make_dispatch(uint32_t raw, uint32_t warp_id = 0, uint32_t pc = 0) {
    DispatchInput in;
    in.decoded = Decoder::decode(raw);
    in.warp_id = warp_id;
    in.pc = pc;
    in.trace.warp_id = warp_id;
    in.trace.pc = pc;
    in.trace.decoded = in.decoded;
    in.trace.results.fill(0);
    return in;
}

// Scheduler-only fixture (mirrors test_warp_scheduler.cpp's SchedulerFixture).
// The scoreboard and branch tracker are wired; execution units are predicted
// scheduler-side, so issue-stage behavior is observable without a real unit
// set. The accumulator-pending and GPRF-pending arrays live in the scoreboard.
struct SchedFixture {
    SimConfig config;
    FunctionalModel func_model;
    Stats stats;
    Scoreboard scoreboard;
    BranchShadowTracker branch_tracker;
    std::vector<WarpState> warps;
    std::unique_ptr<WarpScheduler> scheduler;

    explicit SchedFixture(uint32_t num_warps = 1,
                          uint32_t mul_stages = kMulPipelineStages)
        : config(), func_model(config) {
        config.num_warps = num_warps;
        config.multiply_pipeline_stages = mul_stages;
        config.start_pc = 0;
        func_model = FunctionalModel(config);
        for (uint32_t w = 0; w < num_warps; ++w) {
            warps.emplace_back(4);  // buffer depth 4
            warps.back().reset(0);
        }
        scheduler = std::make_unique<WarpScheduler>(
            num_warps, warps.data(), func_model, stats, mul_stages);
        scheduler->set_dependencies(&scoreboard, &branch_tracker, nullptr);
    }

    void load_and_push(uint32_t warp, uint32_t pc, uint32_t raw) {
        func_model.instruction_memory().write(pc / 4, raw);
        BufferEntry entry;
        entry.decoded = Decoder::decode(raw);
        entry.warp_id = warp;
        entry.pc = pc;
        warps[warp].instr_buffer.push(entry);
    }

    // One issue cycle: seed, evaluate, commit the scheduler and the scoreboard,
    // and apply the scheduler's staged buffer pop (the RegFifo has no seed()).
    // Returns the committed issue output.
    const std::optional<IssueOutput>& tick() {
        scoreboard.seed_next();
        scheduler->seed_next();
        scheduler->evaluate();
        scheduler->commit();
        scoreboard.commit();
        for (auto& w : warps) w.instr_buffer.commit();
        return scheduler->current_output();
    }
};

}  // namespace

// ===========================================================================
// T1 — VDOT8 operand-collect is ONE cycle (was two).
// ===========================================================================
TEST_CASE("Accumulator: VDOT8 operand collection completes in one cycle",
          "[accumulator][operand_collector][timing]") {
    // Spec §2.2/§4.4: VDOT8 reads only rs1/rs2 from the GPRF; the accumulator
    // is read from the separate file on its own port, so it gathers in 1 cycle.
    // A stub that completed in 0 cycles would still produce output the first
    // evaluate(), but a 2-cycle gather (the OLD contract) would NOT — the output
    // would be absent and busy still asserted after the first evaluate(). We
    // assert exactly the 1-cycle shape: output present after the FIRST cycle.
    Stats stats;
    OperandCollector opcoll(stats);

    opcoll.accept(make_issue(encode_vdot8(5, 1, 2)));
    opcoll.commit();
    REQUIRE(opcoll.current_busy());
    opcoll.evaluate();
    opcoll.commit();
    // One evaluate produced the hand-off and freed the slot.
    REQUIRE(opcoll.current_output().has_value());
    REQUIRE_FALSE(opcoll.current_busy());
    REQUIRE(opcoll.current_output()->decoded.type == InstructionType::VDOT8);
    // The accumulator occupies the collector for exactly one cycle, same as any
    // 2-operand op. operand_collector_busy_cycles is incremented once.
    REQUIRE(stats.operand_collector_busy_cycles == 1);
}

// ===========================================================================
// T2 — Two VDOT8 to INDEPENDENT accumulator indices issue on consecutive
//      cycles. The removed 2-cycle SM-wide opcoll cooldown would have forced a
//      one-cycle gap.
// ===========================================================================
TEST_CASE("Accumulator: independent-index VDOT8s issue on consecutive cycles",
          "[accumulator][warp_scheduler][timing]") {
    SchedFixture f(1);
    // acc[3] and acc[4] are independent — no accumulator RAW between them.
    f.load_and_push(0, 0, encode_vdot8(3, 1, 2));
    f.load_and_push(0, 4, encode_vdot8(4, 1, 2));

    // Cycle 0: first VDOT8 issues.
    REQUIRE(f.tick().has_value());
    REQUIRE(f.scheduler->current_output()->decoded.accum_index == 3);
    REQUIRE(f.stats.total_instructions_issued == 1);

    // Cycle 1: the second VDOT8 issues IMMEDIATELY — no opcoll cooldown gap.
    // With the old SM-wide 2-cycle cooldown this cycle would issue NOTHING.
    REQUIRE(f.tick().has_value());
    REQUIRE(f.scheduler->current_output()->decoded.accum_index == 4);
    REQUIRE(f.stats.total_instructions_issued == 2);

    // No issue was ever blocked by an opcoll-cooldown / unit-busy stall.
    REQUIRE(f.stats.warp_stall_unit_busy[0] == 0);
}

// ===========================================================================
// T3 — VDOT8 and MOV_G2A both retire on the ACCUM unit at the MUL pipeline
//      depth (the AccumUnit reuses multiply_pipeline_stages). The ACCUM unit
//      reserves NO GPRF writeback-bitmap slot (offset 0).
// ===========================================================================
TEST_CASE("Accumulator: VDOT8/MOV_G2A retire on the ACCUM unit at the MUL depth",
          "[accumulator][accum_unit][timing]") {
    // (a) Scheduler-side: the ACCUM unit reserves NO GPRF slot (its latency is
    // internal to the unit, not a reserved-slot offset). A MULTIPLY MUL still
    // reserves stages+2.
    REQUIRE(compute_issue_to_writeback_offset(ExecUnit::ACCUM) == 0);
    REQUIRE(compute_issue_to_writeback_offset(ExecUnit::MULTIPLY) ==
            kMulPipelineStages + 2);

    // (b) Component-level: a VDOT8 and a MOV_G2A fed to the AccumUnit produce
    // their result buffer after exactly STAGES evaluates — the same depth a
    // plain MUL takes on the MultiplyUnit. A 0-cycle stub would surface on the
    // first evaluate; a deeper pipeline would surface later.
    auto run_accum_pipeline = [](uint32_t raw) -> uint32_t {
        Stats stats;
        AccumUnit accum(3, stats);
        accum.accept(make_dispatch(raw), /*cycle=*/0);
        uint32_t cycles_to_result = 0;
        for (uint32_t c = 0; c < 16; ++c) {
            accum.evaluate();
            accum.commit();
            ++cycles_to_result;
            if (accum.current_has_result()) break;
        }
        return cycles_to_result;
    };
    auto run_mul_pipeline = [](uint32_t raw) -> uint32_t {
        Stats stats;
        MultiplyUnit mul(3, stats);
        mul.accept(make_dispatch(raw), /*cycle=*/0);
        uint32_t cycles_to_result = 0;
        for (uint32_t c = 0; c < 16; ++c) {
            mul.evaluate();
            mul.commit();
            ++cycles_to_result;
            if (mul.current_has_result()) break;
        }
        return cycles_to_result;
    };

    const uint32_t mul_cycles = run_mul_pipeline(encode_mul(5, 1, 2));
    const uint32_t vdot8_cycles = run_accum_pipeline(encode_vdot8(5, 1, 2));
    const uint32_t mov_g2a_cycles = run_accum_pipeline(encode_mov_g2a(5, 1));
    REQUIRE(mul_cycles == 3);              // STAGES = 3
    REQUIRE(vdot8_cycles == mul_cycles);   // ACCUM reuses the MUL depth
    REQUIRE(mov_g2a_cycles == mul_cycles); // MOV_G2A rides the same pipeline
}

// ===========================================================================
// T3b — The ACCUM unit's result is accum-destined: dest_reg forced to 0 and
//       current_result_writes_accum() is true. MULTIPLY no longer accepts
//       VDOT8 (a VDOT8 fed to MULTIPLY produces no result — has_rd false), and
//       the ALU no longer writes the accumulator.
// ===========================================================================
TEST_CASE("Accumulator: the ACCUM unit routes results to the accum port",
          "[accumulator][accum_unit][timing]") {
    // VDOT8 on the ACCUM unit: accum-destined.
    {
        Stats stats;
        AccumUnit accum(1, stats);
        accum.accept(make_dispatch(encode_vdot8(/*acc=*/6, 1, 2)), /*cycle=*/0);
        accum.evaluate();
        accum.commit();
        REQUIRE(accum.current_has_result());
        REQUIRE(accum.current_result_writes_accum());
        const WritebackEntry wb = accum.consume_result();
        REQUIRE(wb.writes_accum);
        REQUIRE(wb.accum_index == 6);
        REQUIRE(wb.dest_reg == 0);            // GPRF clear path must never fire
        REQUIRE(wb.source_unit == ExecUnit::ACCUM);
    }

    // MOV_G2A on the ACCUM unit: accum-destined too.
    {
        Stats stats;
        AccumUnit accum(1, stats);
        accum.accept(make_dispatch(encode_mov_g2a(/*acc=*/2, 1)), /*cycle=*/0);
        accum.evaluate();
        accum.commit();
        REQUIRE(accum.current_has_result());
        REQUIRE(accum.current_result_writes_accum());
        const WritebackEntry wb = accum.consume_result();
        REQUIRE(wb.writes_accum);
        REQUIRE(wb.accum_index == 2);
        REQUIRE(wb.dest_reg == 0);
    }

    // MULTIPLY no longer accepts VDOT8: a VDOT8 fed to the MultiplyUnit has
    // has_rd=false, so it presents NO writeback result (and never sets the
    // accum-destined flag — MULTIPLY is GPRF-only now).
    {
        Stats stats;
        MultiplyUnit mul(1, stats);
        mul.accept(make_dispatch(encode_vdot8(6, 1, 2)), /*cycle=*/0);
        mul.evaluate();
        mul.commit();
        REQUIRE_FALSE(mul.current_has_result());
        REQUIRE_FALSE(mul.current_result_writes_accum());
    }

    // A plain MUL on MULTIPLY is a GPRF writeback, never accum-destined.
    {
        Stats stats;
        MultiplyUnit mul(1, stats);
        mul.accept(make_dispatch(encode_mul(5, 1, 2)), /*cycle=*/0);
        mul.evaluate();
        mul.commit();
        REQUIRE(mul.current_has_result());
        REQUIRE_FALSE(mul.current_result_writes_accum());
        REQUIRE(mul.consume_result().dest_reg == 5);
    }

    // The ALU no longer writes the accumulator: a MOV_A2G (acc -> gpr) on the
    // ALU is an ordinary GPRF writeback (has_rd=true, writes_accum=false).
    {
        Stats stats;
        ALUUnit alu(stats);
        alu.accept(make_dispatch(encode_mov_a2g(/*rd=*/7, /*acc=*/4)), /*cycle=*/0);
        alu.evaluate();
        alu.commit();
        REQUIRE(alu.current_has_result());
        REQUIRE_FALSE(alu.current_result_writes_accum());
        const WritebackEntry wb = alu.consume_result();
        REQUIRE_FALSE(wb.writes_accum);
        REQUIRE(wb.dest_reg == 7);            // GPRF destination
    }
}

// ===========================================================================
// T3c — AccumUnit is genuinely pipelined: a VDOT8 and a MOV_G2A both accept
//       and retire on the accum port after exactly STAGES evaluates, and the
//       deque accepts a new op every cycle (back-to-back).
// ===========================================================================
TEST_CASE("AccumUnit: VDOT8 and MOV_G2A accept and retire on the accum port",
          "[accumulator][accum_unit][timing]") {
    constexpr uint32_t kStages = 3;

    SECTION("VDOT8 retires after STAGES evaluates, accum-destined") {
        Stats stats;
        AccumUnit accum(kStages, stats);
        accum.accept(make_dispatch(encode_vdot8(/*acc=*/9, 1, 2)), /*cycle=*/0);
        for (uint32_t c = 0; c < kStages - 1; ++c) {
            accum.evaluate();
            accum.commit();
            REQUIRE_FALSE(accum.current_has_result());  // still in flight
        }
        accum.evaluate();
        accum.commit();
        REQUIRE(accum.current_has_result());
        REQUIRE(accum.current_result_writes_accum());
        const WritebackEntry wb = accum.consume_result();
        REQUIRE(wb.source_unit == ExecUnit::ACCUM);
        REQUIRE(wb.accum_index == 9);
        REQUIRE(wb.dest_reg == 0);
        REQUIRE(stats.accum_stats.instructions == 1);
    }

    SECTION("MOV_G2A retires on the same pipeline") {
        Stats stats;
        AccumUnit accum(kStages, stats);
        accum.accept(make_dispatch(encode_mov_g2a(/*acc=*/4, 1)), /*cycle=*/0);
        for (uint32_t c = 0; c < kStages; ++c) {
            accum.evaluate();
            accum.commit();
        }
        REQUIRE(accum.current_has_result());
        REQUIRE(accum.current_result_writes_accum());
        REQUIRE(accum.consume_result().accum_index == 4);
    }

    SECTION("the deque accepts a new op every cycle (back-to-back)") {
        Stats stats;
        AccumUnit accum(kStages, stats);
        // Three VDOT8s issued on three consecutive cycles to independent
        // indices, then drained. consume_result() runs every cycle (mirroring
        // the arbiter draining one result/cycle), so the single result buffer
        // never overwrites an unconsumed result. The fully-pipelined deque
        // accepts a new op each cycle even while older ops are in flight.
        std::vector<uint8_t> retired;
        for (uint32_t c = 0; c < kStages + 6 && retired.size() < 3; ++c) {
            accum.seed_next();
            if (c < 3) {
                accum.accept(make_dispatch(encode_vdot8(/*acc=*/c, 1, 2)), c);
            }
            accum.evaluate();
            accum.commit();
            if (accum.current_has_result()) {
                retired.push_back(accum.consume_result().accum_index);
            }
        }
        // All three accepted (one op/cycle) and retired in program order.
        REQUIRE(stats.accum_stats.instructions == 3);
        REQUIRE(retired.size() == 3);
        REQUIRE(retired[0] == 0);
        REQUIRE(retired[1] == 1);
        REQUIRE(retired[2] == 2);
    }
}

// ===========================================================================
// T4 — Same-index back-to-back VDOT8: the second is ISSUE-stalled until the
//      first's accumulator writeback clears. We assert the ISSUE stall directly
//      (the scheduler reports SCOREBOARD and refuses to issue), not a register
//      value.
// ===========================================================================
TEST_CASE("Accumulator: same-index VDOT8 RAW stalls at issue until acc clears",
          "[accumulator][scoreboard][warp_scheduler][timing]") {
    SchedFixture f(1);
    f.load_and_push(0, 0, encode_vdot8(3, 1, 2));
    f.load_and_push(0, 4, encode_vdot8(3, 1, 2));  // SAME accumulator index 3

    // Cycle 0: first VDOT8 issues, marks acc[3] pending.
    REQUIRE(f.tick().has_value());
    REQUIRE(f.scoreboard.current_accum_pending(0, 3));
    REQUIRE(f.stats.total_instructions_issued == 1);

    // Cycle 1: the second VDOT8 must NOT issue — acc[3] is still pending. The
    // gate is the accumulator pending bit (RAW+WAW), reported as a SCOREBOARD
    // stall. Removing that gate (or a 0-cycle accum writeback) would let it
    // issue here.
    REQUIRE_FALSE(f.tick().has_value());
    REQUIRE(f.scheduler->current_diagnostics()[0] ==
            SchedulerIssueOutcome::SCOREBOARD);
    REQUIRE(f.stats.warp_stall_scoreboard[0] == 1);
    REQUIRE(f.stats.total_instructions_issued == 1);  // still just one issued

    // Cycle 2: standing gate, not a one-shot verdict.
    REQUIRE_FALSE(f.tick().has_value());
    REQUIRE(f.stats.warp_stall_scoreboard[0] == 2);

    // Clear acc[3] (modelling the first VDOT8's accum writeback retiring).
    f.scoreboard.seed_next();
    f.scoreboard.clear_accum_pending(0, 3);
    f.scoreboard.commit();

    // Next cycle: the second VDOT8 now issues.
    REQUIRE(f.tick().has_value());
    REQUIRE(f.scheduler->current_output()->decoded.accum_index == 3);
    REQUIRE(f.stats.total_instructions_issued == 2);
}

// ===========================================================================
// T5 — MOV_G2A writing acc[i] WAW-stalls while a prior write to acc[i] is
//      pending.
// ===========================================================================
TEST_CASE("Accumulator: MOV_G2A WAW stalls while acc index pending",
          "[accumulator][scoreboard][warp_scheduler][timing]") {
    SchedFixture f(1);
    // acc[5] is pending (a prior VDOT8/MOV_G2A is in flight).
    f.scoreboard.seed_next();
    f.scoreboard.set_accum_pending(0, 5);
    f.scoreboard.commit();

    f.load_and_push(0, 0, encode_mov_g2a(5, 1));  // writes acc[5]

    REQUIRE_FALSE(f.tick().has_value());
    REQUIRE(f.scheduler->current_diagnostics()[0] ==
            SchedulerIssueOutcome::SCOREBOARD);
    REQUIRE(f.stats.warp_stall_scoreboard[0] == 1);

    // Clear acc[5]: the MOV_G2A then issues.
    f.scoreboard.seed_next();
    f.scoreboard.clear_accum_pending(0, 5);
    f.scoreboard.commit();
    REQUIRE(f.tick().has_value());
    REQUIRE(f.scheduler->current_output()->decoded.type == InstructionType::MOV_G2A);
}

// ===========================================================================
// T6 — MOV_A2G reading acc[i] RAW-stalls while acc[i] is pending, AND it sets
//      the GPRF pending bit on its rd so a following GPR reader stalls.
// ===========================================================================
TEST_CASE("Accumulator: MOV_A2G RAW stalls on acc and sets GPRF rd pending",
          "[accumulator][scoreboard][warp_scheduler][timing]") {
    SECTION("RAW on the accumulator source") {
        SchedFixture f(1);
        f.scoreboard.seed_next();
        f.scoreboard.set_accum_pending(0, 4);
        f.scoreboard.commit();

        // MOV_A2G x7 <- acc[4]: reads acc[4] (rs1=4 -> accum_index 4).
        f.load_and_push(0, 0, encode_mov_a2g(7, 4));
        REQUIRE_FALSE(f.tick().has_value());
        REQUIRE(f.scheduler->current_diagnostics()[0] ==
                SchedulerIssueOutcome::SCOREBOARD);
    }

    SECTION("MOV_A2G sets GPRF rd pending, stalling a following GPR reader") {
        SchedFixture f(1);
        // MOV_A2G x7 <- acc[4] then ADDI x8, x7, 1 (reads x7).
        f.load_and_push(0, 0, encode_mov_a2g(7, 4));
        f.load_and_push(0, 4, encode_addi(8, 7, 1));

        // Cycle 0: MOV_A2G issues, marks GPR x7 pending (has_rd, writes GPRF).
        REQUIRE(f.tick().has_value());
        REQUIRE(f.scheduler->current_output()->decoded.type ==
                InstructionType::MOV_A2G);
        REQUIRE(f.scoreboard.current_pending(0, 7));  // GPRF rd pending

        // Cycle 1: the dependent ADDI reads x7 -> RAW stall on the GPRF bit.
        REQUIRE_FALSE(f.tick().has_value());
        REQUIRE(f.scheduler->current_diagnostics()[0] ==
                SchedulerIssueOutcome::SCOREBOARD);
    }
}

// ===========================================================================
// T7 — accum and GPRF pending arrays are independent, both directions.
// ===========================================================================
TEST_CASE("Accumulator: GPRF and accumulator pending arrays are independent",
          "[accumulator][scoreboard][timing]") {
    SECTION("VDOT8 to acc[k] does NOT stall when GPR xk is pending") {
        SchedFixture f(1);
        f.scoreboard.seed_next();
        f.scoreboard.set_pending(0, 6);  // GPR x6 pending (not acc[6])
        f.scoreboard.commit();
        // VDOT8 acc[6], x1, x2 — sources x1/x2 clear, destination acc[6].
        f.load_and_push(0, 0, encode_vdot8(6, 1, 2));
        REQUIRE(f.tick().has_value());
        REQUIRE(f.scheduler->current_output()->decoded.type ==
                InstructionType::VDOT8);
    }

    SECTION("GPRF op to xk does NOT stall when acc[k] is pending") {
        SchedFixture f(1);
        f.scoreboard.seed_next();
        f.scoreboard.set_accum_pending(0, 6);  // acc[6] pending (not GPR x6)
        f.scoreboard.commit();
        // ADDI x6, x0, 1 — writes GPR x6; acc[6] pending is irrelevant to it.
        f.load_and_push(0, 0, encode_addi(6, 0, 1));
        REQUIRE(f.tick().has_value());
        REQUIRE(f.scheduler->current_output()->decoded.type ==
                InstructionType::ALU_I);
    }
}

// ===========================================================================
// T8 / T9 — Writeback-arbiter bypass: an ACCUM write and a GPRF write retire
//           the SAME cycle (two physical ports); the accum port needs no
//           single-winner arbitration; a stall-held accum result drains once.
// ===========================================================================
namespace {

// A wb-arbiter harness with an ACCUM-typed source (a VDOT8 accum result) and
// an ALU-typed source (a GPRF result). Both present a committed result the same
// cycle; the test inspects which scoreboard bits clear.
struct BypassHarness {
    Stats stats;
    Scoreboard scoreboard;
    WritebackArbiter arbiter{scoreboard, stats};
    ALUUnit alu{stats};
    AccumUnit accum{1, stats};

    BypassHarness() {
        arbiter.add_source(&accum);
        arbiter.add_source(&alu);
        alu.set_writeback_arbiter(&arbiter);
        accum.set_writeback_arbiter(&arbiter);
    }
};

}  // namespace

TEST_CASE("Accumulator: an ACCUM write and a GPRF write retire the same cycle",
          "[accumulator][writeback][timing]") {
    // T8 (arbitration edge): force EXACTLY two contenders that target DIFFERENT
    // ports — a VDOT8 (accum) from the ACCUM unit and a plain ALU op (GPRF) — to
    // reach writeback the same cycle. Both must retire concurrently: the accum
    // pending bit AND the GPRF pending bit both clear. A single shared port
    // would serialize them (only one bit would clear this cycle).
    BypassHarness h;

    // Pre-mark both destinations pending so the clears are observable.
    h.scoreboard.seed_next();
    h.scoreboard.set_accum_pending(0, 6);  // VDOT8 -> acc[6]
    h.scoreboard.set_pending(0, 5);        // ALU   -> GPR x5
    h.scoreboard.commit();

    // Accept both at cycle 0. seed_next() runs FIRST (it copies current_ ->
    // next_ for the unit's carry-forward state); accept() then stages the new
    // op into next_. Each is a 1-cycle producer (1-stage ACCUM, 1-cycle ALU),
    // so both result buffers become valid after one evaluate/commit.
    h.accum.seed_next();
    h.alu.seed_next();
    h.scoreboard.seed_next();
    h.accum.accept(make_dispatch(encode_vdot8(6, 1, 2)), 0);
    h.alu.accept(make_dispatch(encode_addi(5, 0, 7)), 0);
    h.accum.evaluate();
    h.alu.evaluate();
    h.accum.commit();
    h.alu.commit();
    h.scoreboard.commit();
    REQUIRE(h.accum.current_has_result());
    REQUIRE(h.alu.current_has_result());

    // The arbitration cycle: both sources present a committed result.
    h.accum.seed_next();
    h.alu.seed_next();
    h.scoreboard.seed_next();
    h.arbiter.evaluate();
    REQUIRE_FALSE(h.arbiter.next_writeback_stall());  // no port contention
    h.accum.evaluate();
    h.alu.evaluate();
    h.arbiter.commit();
    h.accum.commit();
    h.alu.commit();
    h.scoreboard.commit();

    // BOTH retired this single cycle — the bypass.
    REQUIRE_FALSE(h.scoreboard.current_accum_pending(0, 6));  // accum cleared
    REQUIRE_FALSE(h.scoreboard.current_pending(0, 5));        // GPRF cleared
    // The GPRF-port committed entry is the ALU op (the accum write retires on
    // the separate port and is NOT exposed as the committed GPRF entry).
    REQUIRE(h.arbiter.current_committed_entry().has_value());
    REQUIRE(h.arbiter.current_committed_entry()->source_unit == ExecUnit::ALU);
    REQUIRE(h.arbiter.current_committed_entry()->dest_reg == 5);
}

TEST_CASE("Accumulator: a stall-held accum result drains exactly once",
          "[accumulator][writeback][timing]") {
    // T9: a load preempts a DUE GPRF writeback, asserting the writeback stall.
    // The accum port is gated on !writeback_stall, so an ACCUM result held
    // through the stall must drain EXACTLY once on the first non-stalled cycle —
    // not zero (lost), not twice (double clear). We count accum-pending clears.
    Stats stats;
    Scoreboard scoreboard;
    WritebackArbiter arbiter(scoreboard, stats);
    AccumUnit accum(1, stats);           // VDOT8 accum source
    QueuedWritebackSource fixed(ExecUnit::TLOOKUP);  // a due GPRF writeback
    QueuedWritebackSource load(ExecUnit::LDST);      // preempts -> stall
    arbiter.add_source(&accum);
    arbiter.add_source(&fixed);
    arbiter.add_source(&load);
    accum.set_writeback_arbiter(&arbiter);

    // Mark the VDOT8 accumulator and the fixed GPRF destination pending.
    scoreboard.seed_next();
    scoreboard.set_accum_pending(0, 6);
    scoreboard.set_pending(0, 9);
    scoreboard.commit();

    // Produce the VDOT8 accum result (valid after one evaluate/commit).
    // seed_next() FIRST, then accept() (which stages into next_).
    accum.seed_next();
    scoreboard.seed_next();
    accum.accept(make_dispatch(encode_vdot8(6, 1, 2)), 0);
    accum.evaluate();
    accum.commit();
    scoreboard.commit();
    REQUIRE(accum.current_has_result());
    REQUIRE(accum.current_result_writes_accum());

    // Count the cycles on which the accum bit is observed to transition pending
    // -> clear. It must clear on exactly one cycle.
    uint32_t accum_clear_events = 0;
    bool prev_pending = scoreboard.current_accum_pending(0, 6);

    for (uint32_t cycle = 0; cycle < 6; ++cycle) {
        // On cycles 0 and 1 inject a due fixed writeback + a preempting load so
        // the arbiter asserts the writeback stall and the accum port is gated.
        if (cycle == 0) {
            WritebackEntry fe;
            fe.valid = true;
            fe.warp_id = 0;
            fe.dest_reg = 9;
            fe.source_unit = ExecUnit::TLOOKUP;
            fixed.enqueue(fe);
        }
        if (cycle <= 1) {
            WritebackEntry le;
            le.valid = true;
            le.warp_id = 0;
            le.dest_reg = 0;  // x0: no scoreboard interaction
            le.source_unit = ExecUnit::LDST;
            load.enqueue(le);
        }

        accum.seed_next();
        scoreboard.seed_next();
        arbiter.evaluate();
        accum.evaluate();
        arbiter.commit();
        accum.commit();        // self-gated on the stall
        scoreboard.commit();

        const bool now_pending = scoreboard.current_accum_pending(0, 6);
        if (prev_pending && !now_pending) ++accum_clear_events;
        prev_pending = now_pending;
    }

    // Exactly one drain — held across the two stall cycles, then drained once.
    REQUIRE(accum_clear_events == 1);
    REQUIRE_FALSE(scoreboard.current_accum_pending(0, 6));
    // The stall fired (the load preempted the due TLOOKUP writeback).
    REQUIRE(stats.fixed_writeback_preempted_cycles >= 1);
}

// ===========================================================================
// T10 — VDOT8 reserves NO GPRF writeback-bitmap slot: it does not block a GPRF
//       writer that would otherwise occupy that slot.
// ===========================================================================
TEST_CASE("Accumulator: VDOT8 reserves no GPRF writeback slot",
          "[accumulator][warp_scheduler][timing]") {
    // A VDOT8 runs on the ACCUM unit (reserves no GPRF bitmap slot) and a MUL
    // runs on the MULTIPLY unit (reserves a GPRF slot). If the VDOT8 wrongly
    // reserved a GPRF bitmap slot, a MUL issuing one cycle later (so its
    // writeback aliases the same GPRF cycle) could be blocked. Because the
    // ACCUM unit reserves nothing on the GPRF bitmap, the MUL issues freely. We
    // issue VDOT8 then MUL on consecutive cycles and confirm both issue with no
    // writeback-contention stall.
    SchedFixture f(1);
    f.load_and_push(0, 0, encode_vdot8(3, 1, 2));  // ACCUM unit: reserves nothing
    f.load_and_push(0, 4, encode_mul(5, 1, 2));    // GPRF: reserves a GPRF slot

    REQUIRE(f.tick().has_value());
    REQUIRE(f.scheduler->current_output()->decoded.type == InstructionType::VDOT8);
    REQUIRE(f.scheduler->current_output()->decoded.target_unit == ExecUnit::ACCUM);

    REQUIRE(f.tick().has_value());
    REQUIRE(f.scheduler->current_output()->decoded.type == InstructionType::MUL);

    REQUIRE(f.stats.total_instructions_issued == 2);
    // No GPRF writeback-bitmap collision occurred (the ACCUM unit reserved
    // none, and the accumulator port needs no bitmap at all).
    REQUIRE(f.stats.scheduler_writeback_contention_stall_cycles[
                exec_unit_index(ExecUnit::MULTIPLY)] == 0);
}

// ===========================================================================
// Tracing / counter negative claim: a VDOT8 stream does not accrue an
// opcoll-busy STALL (the SM-wide cooldown is gone), and each VDOT8 occupies the
// operand collector for exactly one cycle (not two).
// ===========================================================================
TEST_CASE("Accumulator: a VDOT8 stream accrues no opcoll cooldown stall",
          "[accumulator][warp_scheduler][trace]") {
    SchedFixture f(1);
    // Four VDOT8s to four INDEPENDENT accumulator indices — no RAW chain, so
    // each can issue back-to-back. With the OLD 2-cycle SM-wide opcoll cooldown
    // every other cycle would have stalled at the issue gate.
    f.load_and_push(0, 0,  encode_vdot8(0, 1, 2));
    f.load_and_push(0, 4,  encode_vdot8(1, 1, 2));
    f.load_and_push(0, 8,  encode_vdot8(2, 1, 2));
    f.load_and_push(0, 12, encode_vdot8(3, 1, 2));

    for (uint32_t c = 0; c < 4; ++c) {
        REQUIRE(f.tick().has_value());  // an issue every single cycle
    }
    REQUIRE(f.stats.total_instructions_issued == 4);
    // No scheduler scan ever reported an opcoll-busy / unit-busy stall.
    REQUIRE(f.stats.warp_stall_unit_busy[0] == 0);
    for (uint32_t u = 0; u < NUM_REAL_EXEC_UNITS; ++u) {
        REQUIRE(f.stats.scheduler_unit_busy_stall_cycles[u] == 0);
    }
}

// ===========================================================================
// Functional: signed INT8 dot-product boundary (±128) + INT32 wrap, exercised
// through the FunctionalModel accumulator file (extends test_alu coverage to
// the full execute path and the wrap corner).
// ===========================================================================
TEST_CASE("Accumulator: VDOT8 signed boundary and INT32 wrap through the model",
          "[accumulator][functional]") {
    SimConfig config;
    config.num_warps = 1;
    config.start_pc = 0;
    config.kernel_args[0] = 0x80808080;  // x1 = four -128 bytes
    config.kernel_args[1] = 0x80808080;  // x2 = four -128 bytes
    FunctionalModel model(config);

    // One VDOT8 acc[2] += 4 * (-128 * -128) = 4 * 16384 = 65536.
    model.instruction_memory().write(0, encode_vdot8(2, 1, 2));
    model.execute(0, 0);
    REQUIRE(model.accumulator_file().read(0, 0, 2) == 65536u);

    // Drive the accumulator near INT32_MAX and force a two's-complement wrap.
    // Pre-load acc[2] so the next +65536 overflows past 0x7FFFFFFF.
    model.accumulator_file().write(0, 0, 2, 0x7FFFFFFFu - 1000u);
    model.execute(0, 0);  // += 65536
    const uint32_t expected =
        static_cast<uint32_t>((0x7FFFFFFFu - 1000u) + 65536u);  // wraps
    REQUIRE(model.accumulator_file().read(0, 0, 2) == expected);
    // Confirm it actually wrapped into the negative (high bit set) range.
    REQUIRE((expected & 0x80000000u) != 0u);
}

// ===========================================================================
// Phase 2 — the decoupled accumulator-port stall (SHLDA vs the ACCUM unit).
//
// Claim map:
//   P1  SHLDA accum result + AccumUnit result same cycle => SHLDA drains, the
//       LOCAL accum stall asserts, the AccumUnit holds and drains next cycle.
//       [writeback_arbiter accum-port lattice + AccumUnit gated commit]
//   P2  The operand collector freezes ONLY when holding an ACCUM op; a
//       non-ACCUM held op flows through unfrozen.            [operand_collector]
//   P3  Through an accum-port preemption, a GPRF-side unit (MULTIPLY pipeline)
//       and the scheduler's bitmap_head_ keep advancing.    [no GPRF coupling]
//   P4  SHLDA to accumulator index 0 is NOT dropped (the accumulator file has
//       no x0).                                              [shared_memory_unit]
// ===========================================================================
namespace {

uint32_t encode_shlda(uint32_t acc_idx, uint32_t rs1, int32_t imm) {
    // I-type: imm | rs1 | funct3=FUNCT3_SHA | acc_idx(rd field) | OP_SHLD.
    return (static_cast<uint32_t>(imm & 0xFFF) << 20) | (rs1 << 15) |
           (isa::FUNCT3_SHA << 12) | (acc_idx << 7) | isa::OP_SHLD;
}

// Build a SHLDA accum-destined AddrGenFIFOEntry directly. Conflict-free
// (stride-1 word) addresses so the SharedMemoryUnit drains in
// bram_latency + 1 cycles. The functional results are distinguishable per-lane.
AddrGenFIFOEntry make_shlda_entry(uint32_t warp_id, uint8_t accum_index) {
    AddrGenFIFOEntry e;
    e.valid = true;
    e.warp_id = warp_id;
    e.dest_reg = 0;            // accumulator-destined: GPRF rd unused
    e.is_load = false;
    e.is_store = false;
    e.writes_accum = true;     // SHLDA carries its accumulator destination
    e.accum_index = accum_index;
    e.issue_cycle = 0;
    e.trace.warp_id = warp_id;
    e.trace.pc = 0x200;
    e.trace.is_shared_load = true;
    e.trace.decoded = Decoder::decode(encode_shlda(accum_index, 1, 0));
    for (uint32_t i = 0; i < WARP_SIZE; ++i) {
        e.trace.results[i] = 0xB000 + i;
        e.trace.mem_addresses[i] = i << 2;  // stride-1 word: conflict-free
        e.trace.mem_size[i] = 4;
    }
    return e;
}

// A harness pairing the AccumUnit (the fixed-latency accum writer) and the
// SharedMemoryUnit (the SHLDA accum source) on one WritebackArbiter, plus an
// OperandCollector and WarpScheduler so the back-pressure chain is observable.
// bram_latency=1 => a SHLDA accum result is produced every >=2 cycles, the
// single-in-flight property the decoupled stall relies on.
struct AccumPortHarness {
    Stats stats;
    Scoreboard scoreboard;
    WritebackArbiter arbiter{scoreboard, stats};
    AccumUnit accum{1, stats};                       // 1-stage ACCUM pipeline
    MultiplyUnit mul{1, stats};                      // a GPRF-side unit
    RegFifo<AddrGenFIFOEntry> shared_fifo;
    SharedMemoryUnit shmem{32, 1, stats};            // 32 banks, bram_latency 1

    AccumPortHarness() {
        // Registration order: AccumUnit (ACCUM-typed), MULTIPLY, then the
        // SharedMemoryUnit (LDST-typed). The accum-port lattice classifies by
        // type, so order vs the ACCUM source is immaterial.
        arbiter.add_source(&accum);
        arbiter.add_source(&mul);
        arbiter.add_source(&shmem);
        accum.set_writeback_arbiter(&arbiter);
        mul.set_writeback_arbiter(&arbiter);
        shmem.set_shared_mem_fifo(&shared_fifo);
        // ldst_ stays null on shmem -> direct FIFO path; it is writeback-stall-
        // exempt, so it holds no arbiter back-pointer.
    }

    void push_shlda(uint8_t accum_index) {
        shared_fifo.stage_push(make_shlda_entry(0, accum_index));
        shared_fifo.commit();
    }

    // Drain the SharedMemoryUnit standalone until it presents its SHLDA accum
    // result (pop + bram_latency + degree cycles). The unit is writeback-stall-
    // exempt, so ticking it without the arbiter is sound.
    void drain_shmem_until_result() {
        for (uint32_t guard = 0; guard < 16 && !shmem.current_has_result();
             ++guard) {
            shmem.seed_next();
            shmem.evaluate();
            shmem.commit();
            shared_fifo.commit();
        }
    }
};

}  // namespace

TEST_CASE("Phase 2: SHLDA preempts the ACCUM unit; the local stall asserts and "
          "the AccumUnit drains next cycle",
          "[accumulator][shared_accum][writeback][timing]") {
    AccumPortHarness h;

    // (1) Arm the SharedMemoryUnit with a SHLDA into acc[5]. With bram_latency
    // 1 + degree 1 it produces a result after 2 ticks.
    h.push_shlda(5);
    h.drain_shmem_until_result();
    REQUIRE(h.shmem.current_has_result());
    REQUIRE(h.shmem.current_result_writes_accum());

    // (2) Produce an AccumUnit result into acc[5] as well (1-stage pipeline).
    h.scoreboard.seed_next();
    h.scoreboard.set_accum_pending(0, 5);  // SHLDA's destination pending
    h.scoreboard.set_accum_pending(0, 7);  // AccumUnit's destination pending
    h.scoreboard.commit();

    h.accum.seed_next();
    h.accum.accept(make_dispatch(encode_vdot8(7, 1, 2)), 0);
    h.accum.evaluate();
    h.accum.commit();
    REQUIRE(h.accum.current_has_result());
    REQUIRE(h.accum.current_result_writes_accum());

    // (3) The contention cycle: BOTH the SHLDA accum result and the AccumUnit
    // result present at the accumulator port. SHLDA wins; the local stall
    // asserts; the AccumUnit holds.
    h.accum.seed_next();
    h.shmem.seed_next();
    h.scoreboard.seed_next();
    h.arbiter.evaluate();
    REQUIRE(h.arbiter.next_accum_writeback_stall());     // LOCAL stall asserted
    REQUIRE_FALSE(h.arbiter.next_writeback_stall());     // GLOBAL stall NOT asserted
    h.accum.evaluate();
    h.shmem.evaluate();
    h.arbiter.commit();
    h.accum.commit();   // gated by the local accum stall -> holds
    h.shmem.commit();
    h.shared_fifo.commit();
    h.scoreboard.commit();

    // SHLDA drained acc[5]; the AccumUnit's acc[7] is STILL pending (held).
    REQUIRE_FALSE(h.scoreboard.current_accum_pending(0, 5));
    REQUIRE(h.scoreboard.current_accum_pending(0, 7));
    REQUIRE(h.accum.current_has_result());               // result re-presents
    REQUIRE(h.stats.accum_writeback_preempted_cycles == 1);

    // (4) Next cycle: no SHLDA contender (SharedMemoryUnit drained), so the
    // AccumUnit drains its held result.
    REQUIRE_FALSE(h.shmem.current_has_result());
    h.accum.seed_next();
    h.shmem.seed_next();
    h.scoreboard.seed_next();
    h.arbiter.evaluate();
    REQUIRE_FALSE(h.arbiter.next_accum_writeback_stall());  // no contender now
    h.accum.evaluate();
    h.shmem.evaluate();
    h.arbiter.commit();
    h.accum.commit();
    h.shmem.commit();
    h.shared_fifo.commit();
    h.scoreboard.commit();

    // acc[7] retired EXACTLY once (held, then drained) — not lost, not doubled.
    REQUIRE_FALSE(h.scoreboard.current_accum_pending(0, 7));
    REQUIRE_FALSE(h.accum.current_has_result());
    REQUIRE(h.stats.accum_writeback_preempted_cycles == 1);  // still 1
}

TEST_CASE("Phase 2: a GPRF-side MULTIPLY result drains unaffected through an "
          "accum-port preemption",
          "[accumulator][shared_accum][writeback][timing]") {
    // P3 (the GPRF-decoupling half): the SHLDA-vs-AccumUnit preemption asserts
    // ONLY the local accum stall, never the global one, so a GPRF-side MULTIPLY
    // result presenting the same cycle retires normally.
    AccumPortHarness h;

    h.push_shlda(5);
    h.drain_shmem_until_result();
    REQUIRE(h.shmem.current_has_result());

    // AccumUnit result into acc[7]; a MULTIPLY result into GPR x5.
    h.scoreboard.seed_next();
    h.scoreboard.set_accum_pending(0, 7);
    h.scoreboard.set_pending(0, 5);
    h.scoreboard.commit();

    h.accum.seed_next();
    h.mul.seed_next();
    h.accum.accept(make_dispatch(encode_vdot8(7, 1, 2)), 0);
    h.mul.accept(make_dispatch(encode_mul(5, 1, 2)), 0);
    h.accum.evaluate();
    h.mul.evaluate();
    h.accum.commit();
    h.mul.commit();
    REQUIRE(h.accum.current_has_result());
    REQUIRE(h.mul.current_has_result());

    // Contention cycle: SHLDA (accum port) + AccumUnit (accum port) + MULTIPLY
    // (GPRF port). The SHLDA preempts the AccumUnit on the LOCAL accum stall;
    // the MULTIPLY drains on the GPRF port unaffected.
    h.accum.seed_next();
    h.mul.seed_next();
    h.shmem.seed_next();
    h.scoreboard.seed_next();
    h.arbiter.evaluate();
    REQUIRE(h.arbiter.next_accum_writeback_stall());
    REQUIRE_FALSE(h.arbiter.next_writeback_stall());
    h.accum.evaluate();
    h.mul.evaluate();
    h.shmem.evaluate();
    h.arbiter.commit();
    h.accum.commit();
    h.mul.commit();   // NOT gated (global stall is clear) -> drains
    h.shmem.commit();
    h.shared_fifo.commit();
    h.scoreboard.commit();

    // The MULTIPLY GPRF writeback retired this cycle despite the accum-port
    // preemption; the AccumUnit's acc[7] is still held.
    REQUIRE_FALSE(h.scoreboard.current_pending(0, 5));   // GPRF x5 cleared
    REQUIRE(h.scoreboard.current_accum_pending(0, 7));   // acc[7] held
    REQUIRE_FALSE(h.mul.current_has_result());           // MULTIPLY consumed
    REQUIRE(h.arbiter.current_committed_entry().has_value());
    REQUIRE(h.arbiter.current_committed_entry()->source_unit == ExecUnit::MULTIPLY);
}

TEST_CASE("Phase 2: the operand collector freezes ONLY when its held op targets "
          "ACCUM",
          "[accumulator][shared_accum][operand_collector][timing]") {
    // P2: drive the OperandCollector with the LOCAL accum stall asserted by a
    // standalone arbiter, and assert it freezes iff its held output targets
    // ExecUnit::ACCUM.
    Stats stats;
    Scoreboard scoreboard;
    WritebackArbiter arbiter(scoreboard, stats);
    AccumUnit accum(1, stats);
    RegFifo<AddrGenFIFOEntry> shared_fifo;
    SharedMemoryUnit shmem(32, 1, stats);
    arbiter.add_source(&accum);
    arbiter.add_source(&shmem);
    accum.set_writeback_arbiter(&arbiter);
    shmem.set_shared_mem_fifo(&shared_fifo);

    // Arm the SHLDA accum result and an AccumUnit result so the arbiter asserts
    // the local accum stall on the next evaluate.
    shared_fifo.stage_push(make_shlda_entry(0, 5));
    shared_fifo.commit();
    for (uint32_t guard = 0; guard < 16 && !shmem.current_has_result(); ++guard) {
        shmem.seed_next();
        shmem.evaluate();
        shmem.commit();
        shared_fifo.commit();
    }
    REQUIRE(shmem.current_has_result());

    accum.seed_next();
    accum.accept(make_dispatch(encode_vdot8(7, 1, 2)), 0);
    accum.evaluate();
    accum.commit();
    REQUIRE(accum.current_has_result());

    auto drive_collector = [&](uint32_t held_raw) -> bool {
        // Build a collector holding `held_raw` as its committed output, then run
        // one tick with the accum stall asserted and report whether it froze
        // (output preserved == frozen).
        OperandCollector opcoll(stats);
        opcoll.set_writeback_arbiter(&arbiter);
        // Latch the op as the collector's committed output: accept() into the
        // staged slot, evaluate() produces the output, commit() latches it.
        opcoll.seed_next();
        opcoll.accept(make_issue(held_raw));
        opcoll.evaluate();
        opcoll.commit();
        REQUIRE(opcoll.current_output().has_value());

        // The contention tick: arbiter asserts the local accum stall.
        accum.seed_next();
        shmem.seed_next();
        arbiter.evaluate();
        REQUIRE(arbiter.next_accum_writeback_stall());
        opcoll.seed_next();
        opcoll.evaluate();
        const bool stalled = opcoll.next_collector_stalled();
        opcoll.commit();
        // Roll back the accum/shmem so the next probe re-presents the same
        // contention (commit nothing on them here; the harness is read-only on
        // them for this probe).
        return stalled;
    };

    // An ACCUM-targeting held op (VDOT8) => the collector freezes.
    REQUIRE(drive_collector(encode_vdot8(7, 1, 2)) == true);
    // A non-ACCUM held op (a plain ADDI -> ALU) => the collector does NOT
    // freeze; it flows to its own unaffected unit.
    REQUIRE(drive_collector(encode_addi(5, 0, 1)) == false);
}

TEST_CASE("Phase 2: SHLDA to accumulator index 0 is NOT dropped",
          "[accumulator][shared_accum][shared_memory_unit][timing]") {
    // P4: the accumulator file has no hardwired-zero entry, so a SHLDA targeting
    // acc[0] must present a writeback (unlike a GPRF SHLD to x0, which is
    // dropped). Drive a SharedMemoryUnit with a SHLDA into acc[0] and confirm it
    // presents an accum-destined result.
    Stats stats;
    RegFifo<AddrGenFIFOEntry> fifo;
    SharedMemoryUnit unit(32, 1, stats);
    unit.set_shared_mem_fifo(&fifo);

    fifo.stage_push(make_shlda_entry(0, /*accum_index=*/0));
    fifo.commit();

    for (uint32_t guard = 0; guard < 16 && !unit.current_has_result(); ++guard) {
        unit.seed_next();
        unit.evaluate();
        unit.commit();
        fifo.commit();
    }
    REQUIRE(unit.current_has_result());
    REQUIRE(unit.current_result_writes_accum());
    const WritebackEntry wb = unit.consume_result();
    REQUIRE(wb.valid);
    REQUIRE(wb.writes_accum);
    REQUIRE(wb.accum_index == 0);
    REQUIRE(wb.dest_reg == 0);  // route_dest forces dest_reg 0 (no GPRF clear)
    // It was NOT counted as an x0 drop (that path is GPRF-only).
    REQUIRE(stats.loads_dropped_x0 == 0);
}

TEST_CASE("Phase 2: a stalled collector makes the scheduler issue nothing but "
          "keep its bookkeeping advancing",
          "[accumulator][shared_accum][warp_scheduler][timing]") {
    // P3 (the scheduler half): when the operand collector is frozen by the
    // LOCAL accum stall (holding an ACCUM op), the scheduler must issue NOTHING
    // (COLLECTOR_STALL diagnostic) while still running its top-of-evaluate
    // bookkeeping (round-robin advance, bitmap_head_ advance). It does NOT
    // early-return like the global stall. The observable consequences:
    //   * output_ is nullopt this cycle; the diagnostic is COLLECTOR_STALL.
    //   * the round-robin pointer advanced (the next cycle's scan starts one
    //     warp over) — proving the bookkeeping ran rather than freezing.
    SimConfig config;
    config.num_warps = 2;
    config.start_pc = 0;
    FunctionalModel func_model(config);
    Stats stats;
    Scoreboard scoreboard;
    BranchShadowTracker branch_tracker;
    WritebackArbiter arbiter(scoreboard, stats);
    AccumUnit accum(1, stats);
    RegFifo<AddrGenFIFOEntry> shared_fifo;
    SharedMemoryUnit shmem(32, 1, stats);
    OperandCollector opcoll(stats);

    std::vector<WarpState> warps;
    for (uint32_t w = 0; w < 2; ++w) {
        warps.emplace_back(4);
        warps.back().reset(0);
    }
    WarpScheduler scheduler(2, warps.data(), func_model, stats);
    scheduler.set_dependencies(&scoreboard, &branch_tracker, nullptr);
    scheduler.set_writeback_arbiter(&arbiter);
    scheduler.set_operand_collector(&opcoll);
    opcoll.set_writeback_arbiter(&arbiter);
    arbiter.add_source(&accum);
    arbiter.add_source(&shmem);
    accum.set_writeback_arbiter(&arbiter);
    shmem.set_shared_mem_fifo(&shared_fifo);

    // Give both warps an ADDI ready to issue.
    auto push = [&](uint32_t warp, uint32_t pc, uint32_t raw) {
        func_model.instruction_memory().write(pc / 4, raw);
        BufferEntry e;
        e.decoded = Decoder::decode(raw);
        e.warp_id = warp;
        e.pc = pc;
        warps[warp].instr_buffer.push(e);
    };
    push(0, 0, encode_addi(5, 0, 1));
    push(1, 0, encode_addi(6, 0, 2));

    // Arm the SHLDA accum result + an AccumUnit result so the arbiter asserts
    // the local accum stall, and latch an ACCUM op as the opcoll's committed
    // output so its next_collector_stalled() drives true.
    shared_fifo.stage_push(make_shlda_entry(0, 5));
    shared_fifo.commit();
    for (uint32_t g = 0; g < 16 && !shmem.current_has_result(); ++g) {
        shmem.seed_next();
        shmem.evaluate();
        shmem.commit();
        shared_fifo.commit();
    }
    accum.seed_next();
    accum.accept(make_dispatch(encode_vdot8(7, 1, 2)), 0);
    accum.evaluate();
    accum.commit();
    opcoll.seed_next();
    opcoll.accept(make_issue(encode_vdot8(7, 1, 2)));
    opcoll.evaluate();   // produces the ACCUM-targeting output
    opcoll.commit();     // latch it as committed output
    REQUIRE(opcoll.current_output().has_value());

    // The stalled cycle: arbiter asserts the local accum stall; opcoll (holding
    // an ACCUM op) drives collector_stalled; the scheduler reads it.
    scoreboard.seed_next();
    accum.seed_next();
    shmem.seed_next();
    opcoll.seed_next();
    scheduler.seed_next();
    arbiter.evaluate();
    REQUIRE(arbiter.next_accum_writeback_stall());
    opcoll.evaluate();   // drives collector_stalled (ACCUM output held)
    REQUIRE(opcoll.next_collector_stalled());
    scheduler.evaluate();  // reads collector_stalled -> issues nothing
    scheduler.commit();
    arbiter.commit();
    accum.commit();   // held (local stall)
    opcoll.commit();  // frozen (holds the ACCUM op)
    shmem.commit();
    shared_fifo.commit();
    scoreboard.commit();
    for (auto& w : warps) w.instr_buffer.commit();

    // The scheduler issued NOTHING this cycle (committed output is nullopt).
    REQUIRE_FALSE(scheduler.current_output().has_value());
    // Both active warps got the COLLECTOR_STALL diagnostic (committed). This is
    // the proof the scheduler ran its evaluate() body and merely suppressed
    // issue, rather than early-returning as it does on the GLOBAL writeback
    // stall: an early-return leaves diagnostics at their seeded INACTIVE value
    // and never advances bitmap_head_, whereas COLLECTOR_STALL is only written
    // on the post-bookkeeping issue path.
    REQUIRE(scheduler.current_diagnostics()[0] == SchedulerIssueOutcome::COLLECTOR_STALL);
    REQUIRE(scheduler.current_diagnostics()[1] == SchedulerIssueOutcome::COLLECTOR_STALL);

    // No instruction was issued during the stall (bookkeeping advanced, issue
    // suppressed). The buffers still hold their ops.
    REQUIRE(stats.total_instructions_issued == 0);
    REQUIRE_FALSE(warps[0].instr_buffer.is_empty());
    REQUIRE_FALSE(warps[1].instr_buffer.is_empty());
}
