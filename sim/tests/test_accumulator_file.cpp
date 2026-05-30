// Adversarial tests for the decoupled VDOT8 accumulator register file.
//
// VDOT8 accumulation was moved out of the GPRF into a dedicated 16-entry
// per-lane accumulator file (spec §2.2, §2.2.1, §7.1, §8) with two new move
// instructions (MOV_G2A / MOV_A2G) and a SECOND independent accumulator
// writeback port (the writeback-arbiter bypass, §4.7). This file targets the
// TIMING claims that change as a result — they are the primary obligation here,
// because functional value correctness is oracle-carried by the functional
// model. Each timing test is built so it would FAIL if the timing logic were
// stubbed to 0 cycles or the relevant gate were removed.
//
// Claim map (see the task brief):
//   T1  VDOT8 operand-collect == 1 cycle (was 2).            [operand_collector]
//   T2  Two independent-index VDOT8s issue back-to-back.     [warp_scheduler]
//   T3  VDOT8 issue->writeback offset == MUL (no +1).        [execution_unit]
//   T4  Same-index VDOT8 RAW stalls at issue.                [scoreboard+sched]
//   T5  MOV_G2A WAW stalls while acc[i] pending.             [scoreboard+sched]
//   T6  MOV_A2G RAW stalls; sets GPRF rd pending.            [scoreboard+sched]
//   T7  accum/GPRF pending arrays are independent.           [scoreboard]
//   T8  VDOT8 accum + GPRF writeback retire same cycle.      [writeback bypass]
//   T9  accum-port reservation; stall-held accum drains once.[arbiter+sched]
//   T10 VDOT8 reserves NO GPRF writeback-bitmap slot.        [warp_scheduler]

#include "catch.hpp"

#include "gpu_sim/config.h"
#include "gpu_sim/decoder.h"
#include "gpu_sim/functional/functional_model.h"
#include "gpu_sim/isa.h"
#include "gpu_sim/stats.h"
#include "gpu_sim/timing/alu_unit.h"
#include "gpu_sim/timing/branch_shadow_tracker.h"
#include "gpu_sim/timing/multiply_unit.h"
#include "gpu_sim/timing/operand_collector.h"
#include "gpu_sim/timing/scoreboard.h"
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
// T3 — VDOT8 issue->writeback offset is the MUL offset exactly (no +1), and it
//      reaches the arbiter accum-destined at the same relative cycle as a MUL.
// ===========================================================================
TEST_CASE("Accumulator: VDOT8 issue-to-writeback offset equals MUL (no +1)",
          "[accumulator][execution_unit][timing]") {
    // (a) The scheduler reserves against this offset. VDOT8 reaches the arbiter
    // via the MULTIPLY unit, so its reservation distance is exactly
    // compute_issue_to_writeback_offset(MULTIPLY) = stages + 2. The OLD contract
    // added +1 for VDOT8; a 0-cycle stub would not yield stages+2 either.
    REQUIRE(compute_issue_to_writeback_offset(ExecUnit::MULTIPLY) ==
            kMulPipelineStages + 2);

    // (b) Component-level: a plain MUL and an accum-destined VDOT8 fed to the
    // SAME multiply pipeline produce their result buffer on the SAME relative
    // cycle. Both are accepted at cycle 0; with a 3-stage pipeline the result
    // appears after exactly 3 evaluates. If VDOT8 carried an extra latency it
    // would surface a cycle later than the MUL.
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
    const uint32_t vdot8_cycles = run_mul_pipeline(encode_vdot8(5, 1, 2));
    REQUIRE(mul_cycles == 3);            // STAGES = 3
    REQUIRE(vdot8_cycles == mul_cycles); // VDOT8 lands on the SAME cycle, not +1
}

// ===========================================================================
// T3b — The VDOT8 result presented to the arbiter is accum-destined: dest_reg
//       is forced to 0 and current_result_writes_accum() is true.
// ===========================================================================
TEST_CASE("Accumulator: VDOT8 multiply result is routed to the accum port",
          "[accumulator][execution_unit][timing]") {
    Stats stats;
    MultiplyUnit mul(1, stats);
    mul.accept(make_dispatch(encode_vdot8(/*acc=*/6, 1, 2)), /*cycle=*/0);
    mul.evaluate();
    mul.commit();
    REQUIRE(mul.current_has_result());
    // Accum-destined: the GPRF clear path must never fire (dest_reg forced 0),
    // and the arbiter routes it to the separate accum port.
    REQUIRE(mul.current_result_writes_accum());
    const WritebackEntry wb = mul.consume_result();
    REQUIRE(wb.writes_accum);
    REQUIRE(wb.accum_index == 6);
    REQUIRE(wb.dest_reg == 0);

    // A plain MUL is NOT accum-destined.
    Stats stats2;
    MultiplyUnit mul2(1, stats2);
    mul2.accept(make_dispatch(encode_mul(5, 1, 2)), /*cycle=*/0);
    mul2.evaluate();
    mul2.commit();
    REQUIRE(mul2.current_has_result());
    REQUIRE_FALSE(mul2.current_result_writes_accum());
    REQUIRE(mul2.consume_result().dest_reg == 5);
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
// T8 / T9 — Writeback-arbiter bypass: a VDOT8 accum write and a GPRF write
//           retire the SAME cycle (two physical ports); the accum port needs no
//           single-winner arbitration; a stall-held accum result drains once.
// ===========================================================================
namespace {

// A wb-arbiter harness with a MULTIPLY-typed source (a VDOT8 accum result) and
// an ALU-typed source (a GPRF result). Both present a committed result the same
// cycle; the test inspects which scoreboard bits clear.
struct BypassHarness {
    Stats stats;
    Scoreboard scoreboard;
    WritebackArbiter arbiter{scoreboard, stats};
    ALUUnit alu{stats};
    MultiplyUnit mul{1, stats};

    BypassHarness() {
        arbiter.add_source(&mul);
        arbiter.add_source(&alu);
        alu.set_writeback_arbiter(&arbiter);
        mul.set_writeback_arbiter(&arbiter);
    }
};

}  // namespace

TEST_CASE("Accumulator: a VDOT8 accum write and a GPRF write retire the same cycle",
          "[accumulator][writeback][timing]") {
    // T8 (arbitration edge): force EXACTLY two contenders that target DIFFERENT
    // ports — a VDOT8 (accum) from MULTIPLY and a plain ALU op (GPRF) — to reach
    // writeback the same cycle. Both must retire concurrently: the accum pending
    // bit AND the GPRF pending bit both clear. A single shared port would
    // serialize them (only one bit would clear this cycle).
    BypassHarness h;

    // Pre-mark both destinations pending so the clears are observable.
    h.scoreboard.seed_next();
    h.scoreboard.set_accum_pending(0, 6);  // VDOT8 -> acc[6]
    h.scoreboard.set_pending(0, 5);        // ALU   -> GPR x5
    h.scoreboard.commit();

    // Accept both at cycle 0. seed_next() runs FIRST (it copies current_ ->
    // next_ for the unit's carry-forward state); accept() then stages the new
    // op into next_. Each is a 1-cycle producer (1-stage MUL, 1-cycle ALU), so
    // both result buffers become valid after one evaluate/commit.
    h.mul.seed_next();
    h.alu.seed_next();
    h.scoreboard.seed_next();
    h.mul.accept(make_dispatch(encode_vdot8(6, 1, 2)), 0);
    h.alu.accept(make_dispatch(encode_addi(5, 0, 7)), 0);
    h.mul.evaluate();
    h.alu.evaluate();
    h.mul.commit();
    h.alu.commit();
    h.scoreboard.commit();
    REQUIRE(h.mul.current_has_result());
    REQUIRE(h.alu.current_has_result());

    // The arbitration cycle: both sources present a committed result.
    h.mul.seed_next();
    h.alu.seed_next();
    h.scoreboard.seed_next();
    h.arbiter.evaluate();
    REQUIRE_FALSE(h.arbiter.next_writeback_stall());  // no port contention
    h.mul.evaluate();
    h.alu.evaluate();
    h.arbiter.commit();
    h.mul.commit();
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
    // The accum port is gated on !writeback_stall, so a VDOT8 accum result held
    // through the stall must drain EXACTLY once on the first non-stalled cycle —
    // not zero (lost), not twice (double clear). We count accum-pending clears.
    Stats stats;
    Scoreboard scoreboard;
    WritebackArbiter arbiter(scoreboard, stats);
    MultiplyUnit mul(1, stats);          // VDOT8 accum source
    QueuedWritebackSource fixed(ExecUnit::TLOOKUP);  // a due GPRF writeback
    QueuedWritebackSource load(ExecUnit::LDST);      // preempts -> stall
    arbiter.add_source(&mul);
    arbiter.add_source(&fixed);
    arbiter.add_source(&load);
    mul.set_writeback_arbiter(&arbiter);

    // Mark the VDOT8 accumulator and the fixed GPRF destination pending.
    scoreboard.seed_next();
    scoreboard.set_accum_pending(0, 6);
    scoreboard.set_pending(0, 9);
    scoreboard.commit();

    // Produce the VDOT8 accum result (valid after one evaluate/commit).
    // seed_next() FIRST, then accept() (which stages into next_).
    mul.seed_next();
    scoreboard.seed_next();
    mul.accept(make_dispatch(encode_vdot8(6, 1, 2)), 0);
    mul.evaluate();
    mul.commit();
    scoreboard.commit();
    REQUIRE(mul.current_has_result());
    REQUIRE(mul.current_result_writes_accum());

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

        mul.seed_next();
        scoreboard.seed_next();
        arbiter.evaluate();
        mul.evaluate();
        arbiter.commit();
        mul.commit();          // self-gated on the stall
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
// T9b — Accumulator writeback-slot reservation: a VDOT8 (MULTIPLY) and a
//       MOV_G2A (ALU) whose accum writebacks would land the same cycle collide
//       on the accum bitmap, and the scheduler refuses the second.
// ===========================================================================
TEST_CASE("Accumulator: scheduler refuses a colliding accumulator-port writer",
          "[accumulator][warp_scheduler][timing]") {
    // The separate accumulator writeback port carries at most one result per
    // cycle. A MOV_G2A (ALU, offset 3) is the only buffered op; we pre-reserve
    // the accum-bitmap slot its writeback would land on, modelling an in-flight
    // VDOT8/MOV_G2A that already claimed that accum port cycle. The scheduler
    // must refuse the MOV_G2A on the accum-port reservation, NOT the GPRF
    // bitmap. test_reserve_accum_writeback_slot stamps before evaluate()
    // advances bitmap_head_, so reserve at ALU_offset + 1 to land on the
    // post-advance gate slot.
    SchedFixture f(1);
    f.load_and_push(0, 0, encode_mov_g2a(4, 1));  // writes acc[4], ALU unit

    const uint32_t alu_offset = compute_issue_to_writeback_offset(ExecUnit::ALU);
    f.scoreboard.seed_next();
    f.scheduler->seed_next();
    f.scheduler->test_reserve_accum_writeback_slot(ExecUnit::ALU, alu_offset + 1);
    f.scheduler->evaluate();
    f.scheduler->commit();
    f.scoreboard.commit();
    for (auto& w : f.warps) w.instr_buffer.commit();

    REQUIRE_FALSE(f.scheduler->current_output().has_value());
    // The block is an accum-port writeback contention, accounted under the
    // target unit (ALU) per the spec §4.3 / trace_and_perf_counters.md.
    REQUIRE(f.stats.scheduler_writeback_contention_stall_cycles[
                exec_unit_index(ExecUnit::ALU)] == 1);
}

// ===========================================================================
// T10 — VDOT8 reserves NO GPRF writeback-bitmap slot: it does not block a GPRF
//       writer that would otherwise occupy that slot.
// ===========================================================================
TEST_CASE("Accumulator: VDOT8 reserves no GPRF writeback slot",
          "[accumulator][warp_scheduler][timing]") {
    // A MUL (GPRF) and a VDOT8 (accum) both target the MULTIPLY unit with the
    // same offset. If VDOT8 wrongly reserved a GPRF bitmap slot, a MUL issuing
    // one cycle later (so its writeback aliases the same GPRF cycle) would be
    // blocked. Because VDOT8 reserves only the SEPARATE accum bitmap, the MUL
    // issues freely. We issue VDOT8 then MUL on consecutive cycles and confirm
    // both issue with no writeback-contention stall.
    SchedFixture f(1);
    f.load_and_push(0, 0, encode_vdot8(3, 1, 2));  // accum: reserves accum slot
    f.load_and_push(0, 4, encode_mul(5, 1, 2));    // GPRF: reserves GPRF slot

    REQUIRE(f.tick().has_value());
    REQUIRE(f.scheduler->current_output()->decoded.type == InstructionType::VDOT8);

    REQUIRE(f.tick().has_value());
    REQUIRE(f.scheduler->current_output()->decoded.type == InstructionType::MUL);

    REQUIRE(f.stats.total_instructions_issued == 2);
    // No GPRF writeback-bitmap collision occurred (VDOT8 reserved none).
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
    for (uint32_t w = 0; w < MAX_WARPS; ++w) {
        for (uint32_t u = 0; u < 6; ++u) {
            REQUIRE(f.stats.scheduler_unit_busy_stall_cycles[u] == 0);
        }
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
