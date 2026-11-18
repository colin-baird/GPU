#include "catch.hpp"
#include "gpu_sim/timing/warp_scheduler.h"
#include "gpu_sim/timing/writeback_arbiter.h"
#include "gpu_sim/timing/scoreboard.h"
#include "gpu_sim/timing/branch_shadow_tracker.h"
#include "gpu_sim/timing/tensor_unit.h"
#include "gpu_sim/timing/ldst_unit.h"
#include "gpu_sim/timing/reg.h"
#include "gpu_sim/timing/shared_memory_unit.h"
#include "gpu_sim/functional/functional_model.h"
#include "gpu_sim/decoder.h"
#include "gpu_sim/isa.h"
#include "queued_writeback_source.h"
#include "rv32_encode.h"

using namespace gpu_sim;

// Instruction encoding helpers -- shared positional/mnemonic encoders come from
// rv32_encode.h; the tensor / shared-memory / TLOOKUP helpers below are local.

// TMMA.LO rs1, rd_field(b_base), imm12 — I-type, custom-0 funct3=0x0. rs1 is
// the activation SMEM base; the rd FIELD (not a GPRF write) is the weight
// SMEM base; imm12 is the TMEM base row.
static uint32_t encode_tmma_lo(uint32_t rs1, uint32_t b_base_field, int32_t tmem_row) {
    return i_type(tmem_row, rs1, isa::FUNCT3_TMMA_LO, b_base_field, isa::OP_TENSOR);
}

// TMEMRD rd, imm12 — real GPRF destination, no GPRF sources.
static uint32_t encode_tmemrd(uint32_t rd, int32_t tmem_row) {
    return i_type(tmem_row, 0, isa::FUNCT3_TMEMRD, rd, isa::OP_TENSOR);
}

// TWAIT imm12 (v1: must be 0) — no operands, issue-consumed like BARRIER.
static uint32_t encode_twait() {
    return i_type(0, 0, isa::FUNCT3_TWAIT, 0, isa::OP_TENSOR);
}

// BARRIER — all-warp synchronization (custom-2 opcode, funct3=0x0). No operands.
static uint32_t encode_barrier() {
    return i_type(0, 0, isa::FUNCT3_BARRIER, 0, isa::OP_SHLD);
}

// TLOOKUP rd, rs1, imm — custom-1 funct3=0, targets the (iterative) SFU unit.
static uint32_t encode_tlookup(uint32_t rd, uint32_t rs1, int32_t imm) {
    return i_type(imm, rs1, isa::FUNCT3_TLOOKUP_RAW, rd, isa::OP_TLOOKUP);
}

struct SchedulerFixture {
    SimConfig config;
    FunctionalModel func_model;
    Stats stats;
    Scoreboard scoreboard;
    BranchShadowTracker branch_tracker;
    std::vector<WarpState> warps;
    std::unique_ptr<WarpScheduler> scheduler;

    SchedulerFixture(uint32_t num_warps = 4,
                     uint32_t multiply_pipeline_stages = kMulPipelineStages)
        : config(), func_model(config) {
        config.num_warps = num_warps;
        config.multiply_pipeline_stages = multiply_pipeline_stages;
        config.start_pc = 0;
        func_model = FunctionalModel(config);

        for (uint32_t w = 0; w < num_warps; ++w) {
            warps.emplace_back(2); // buffer depth 2
            warps.back().reset(0);
        }

        scheduler = std::make_unique<WarpScheduler>(
            num_warps, warps.data(), func_model, stats,
            config.multiply_pipeline_stages);
        // The scoreboard and branch_tracker are wired via set_dependencies().
        // The scheduler predicts unit availability from its own issue
        // scoreboard (unit_busy_ countdowns + the writeback bitmap). ldst
        // stays null (the LDST FIFO gate sees an empty FIFO). Tests that need
        // to gate a specific unit busy or a writeback slot drive the
        // scoreboard directly via test_set_unit_busy() /
        // test_reserve_writeback_slot().
        scheduler->set_dependencies(&scoreboard, &branch_tracker, nullptr);
    }

    // Push a decoded instruction into a warp's buffer
    void push_instr(uint32_t warp, uint32_t raw, uint32_t pc) {
        BufferEntry entry;
        entry.decoded = Decoder::decode(raw);
        entry.warp_id = warp;
        entry.pc = pc;
        warps[warp].instr_buffer.push(entry);
    }

    // Load instructions into instruction memory and push decoded versions to buffers
    void load_and_push(uint32_t warp, uint32_t pc, uint32_t raw) {
        func_model.instruction_memory().write(pc / 4, raw);
        push_instr(warp, raw, pc);
    }

    // Apply the per-warp staged instruction-buffer pops. The scheduler stages a
    // pop on issue (warp_scheduler.cpp); TimingModel::tick() applies it at the
    // cycle boundary via the per-warp commit. Fixtures bypass tick(), so call
    // this each cycle to advance the buffer front past an issued/consumed op.
    void commit_buffers() {
        for (auto& w : warps) {
            w.instr_buffer.commit();
        }
    }

    // One scheduler cycle: seed, evaluate, commit, then apply the staged buffer
    // pops and the scoreboard's issue-side set_pending. Mirrors the per-tick
    // ordering TimingModel drives.
    //
    // The issue stage is three registered ranks deep (spec §4.3). For an
    // entry pushed before step 1:
    //   step 1  ELIG judges it (nothing counted, buffer intact, no output);
    //   step 2  SELECT picks it (total_instructions_issued moves, the buffer
    //           pops, the scoreboard set commits, current_act_output() holds
    //           the record; a refused entry is first counted here);
    //   step 3  ACT publishes it: current_output() holds the record.
    // Stall counters and current_diagnostics() are attributed at the SELECT
    // step, one step after the verdict they report was judged.
    void step() {
        scoreboard.seed_next();
        scheduler->evaluate();
        scheduler->commit();
        commit_buffers();
        scoreboard.commit();
    }

    uint32_t arrived_count() const {
        const auto& bits = scheduler->current_barrier_arrived();
        uint32_t n = 0;
        for (uint32_t w = 0; w < warps.size(); ++w) {
            if (bits[w]) ++n;
        }
        return n;
    }
};

TEST_CASE("WarpScheduler: issues from non-empty buffer", "[scheduler]") {
    // Spec §4.3: ELIG at step 1, SELECT at step 2 (the pick: the issue count
    // moves, the buffer pops, the record enters the SELECT->ACT rank), ACT at
    // step 3 (the record stands on the REGISTERED issue face).
    SchedulerFixture f(1);
    f.load_and_push(0, 0, ADDI(5, 0, 42));

    f.step();  // ELIG
    REQUIRE_FALSE(f.scheduler->current_act_output().has_value());
    REQUIRE_FALSE(f.scheduler->current_output().has_value());
    REQUIRE(f.stats.total_instructions_issued == 0);
    REQUIRE_FALSE(f.warps[0].instr_buffer.is_empty());

    f.step();  // SELECT
    REQUIRE(f.scheduler->current_act_output().has_value());
    REQUIRE(f.scheduler->current_act_output()->warp_id == 0);
    REQUIRE_FALSE(f.scheduler->current_output().has_value());
    REQUIRE(f.stats.total_instructions_issued == 1);
    REQUIRE(f.warps[0].instr_buffer.is_empty());

    f.step();  // ACT
    REQUIRE(f.scheduler->current_output().has_value());
    REQUIRE(f.scheduler->current_output()->warp_id == 0);
    REQUIRE(f.stats.total_instructions_issued == 1);
}

TEST_CASE("WarpScheduler: skips warp with empty buffer", "[scheduler]") {
    SchedulerFixture f(2);
    // Only warp 1 has an instruction
    f.load_and_push(1, 0, ADDI(5, 0, 42));

    f.step();  // ELIG
    f.step();  // SELECT
    f.step();  // ACT

    REQUIRE(f.scheduler->current_output().has_value());
    REQUIRE(f.scheduler->current_output()->warp_id == 1);
    // An empty face is counted at every SELECT (spec §4.3): three steps,
    // three counts for warp 0.
    REQUIRE(f.stats.warp_stall_buffer_empty[0] == 3);
}

TEST_CASE("WarpScheduler: stalls on scoreboard hazard", "[scheduler]") {
    SchedulerFixture f(1);

    // x5 is pending (e.g., from a previous load)
    f.scoreboard.seed_next();
    f.scoreboard.set_pending(0, 5);
    f.scoreboard.commit();

    // Push ADDI x6, x5, 1 -- reads x5 which is pending
    f.load_and_push(0, 0, ADDI(6, 5, 1));

    // Step 1 judges the RAW (a SCOREBOARD verdict); step 2's SELECT reads
    // the verdict and counts the stall (spec §4.3, §8).
    f.step();
    REQUIRE(f.stats.warp_stall_scoreboard[0] == 0);
    f.step();

    REQUIRE_FALSE(f.scheduler->current_act_output().has_value());
    REQUIRE_FALSE(f.scheduler->current_output().has_value());
    REQUIRE(f.stats.warp_stall_scoreboard[0] == 1);
}

TEST_CASE("WarpScheduler: TMMA issues and increments the outstanding-tensor counter",
          "[scheduler][scoreboard][tensor]") {
    // Spec §4.3/§8: every TMMA/TMEMLD/TMEMZ increments the issuing warp's
    // outstanding-tensor counter at issue (no bitmap reservation, no
    // unit-busy poll -- TENSOR is off-arbiter). With no TensorUnit wired the
    // FIFO gate treats the FIFO as never full, so this warp is free to issue.
    SchedulerFixture f(1);
    f.load_and_push(0, 0, encode_tmma_lo(5, 6, 3));

    REQUIRE(f.scoreboard.current_outstanding_tensor(0) == 0);

    f.step();  // ELIG
    f.step();  // SELECT: the pick increments the counter (committed here)
    REQUIRE(f.scoreboard.current_outstanding_tensor(0) == 1);
    REQUIRE(f.stats.total_instructions_issued == 1);
    REQUIRE(f.scheduler->current_act_output().has_value());

    f.step();  // ACT
    REQUIRE(f.scheduler->current_output().has_value());
    REQUIRE(f.scheduler->current_output()->decoded.type == InstructionType::TMMA);
    REQUIRE(f.stats.total_instructions_issued == 1);
    REQUIRE(f.scoreboard.current_outstanding_tensor(0) == 1);
}

TEST_CASE("WarpScheduler: TMEMRD issues at a nonzero outstanding-tensor counter (no gate)",
          "[scheduler][scoreboard][tensor]") {
    // Spec §4.3/§8: the outstanding-tensor counter drives exactly ONE issue
    // gate, TWAIT's. TMEMRD has none -- it is scheduled like any other
    // ALU-path op and may issue at any outstanding count; ordering it against
    // the warp's own queued TMEM writes is software's TWAIT discipline (a
    // read of a still-pending row is UNPREDICTABLE, §7.1).
    //
    // Not vacuous: the counter is deliberately left at 1 for the whole test,
    // so a TMEMRD gate keyed on the counter would hold this issue forever.
    // The paired TWAIT case below (same fixture shape, same nonzero counter)
    // is the control proving the counter itself is live and readable here.
    SchedulerFixture f(1);

    f.scoreboard.seed_next();
    f.scoreboard.increment_outstanding_tensor(0);
    f.scoreboard.commit();

    f.load_and_push(0, 0, encode_tmemrd(5, 2));

    f.step();  // ELIG
    f.step();  // SELECT
    f.step();  // ACT

    REQUIRE(f.scoreboard.current_outstanding_tensor(0) == 1);
    REQUIRE(f.scheduler->current_output().has_value());
    REQUIRE(f.scheduler->current_output()->decoded.type == InstructionType::TMEM_READ);
    REQUIRE(f.stats.warp_stall_scoreboard[0] == 0);
    REQUIRE(f.stats.total_instructions_issued == 1);
    // The audit counter fires: this read issued without a preceding drain.
    // (No TmemHazardTracker is wired in this fixture, so the row-pending
    // violation counter stays 0 -- that path is covered end-to-end in
    // test_tmem_hazard_tracker.cpp / test_twait_interlock.cpp.)
    REQUIRE(f.stats.tmemrd_issued_nonzero_count == 1);
    REQUIRE(f.stats.tmemrd_hazard_violations == 0);
}

TEST_CASE("WarpScheduler: TMEMRD still honors the ordinary GPRF WAW gate",
          "[scheduler][scoreboard][tensor]") {
    // Negative-space companion to the case above: TMEMRD has no counter gate,
    // but it still runs its ORDINARY scoreboard checks. TMEMRD marks
    // its GPRF rd pending like any ALU-path op (spec §8), so a TMEMRD whose rd
    // already has an in-flight write is held on WAW exactly like an ADDI.
    SchedulerFixture f(1);

    f.scoreboard.seed_next();
    f.scoreboard.set_pending(0, 5);  // an in-flight write to x5
    f.scoreboard.commit();

    f.load_and_push(0, 0, encode_tmemrd(5, 2));  // TMEMRD -> x5

    f.step();  // ELIG judges the WAW
    f.step();  // SELECT counts it
    REQUIRE_FALSE(f.scheduler->current_output().has_value());
    REQUIRE(f.stats.warp_stall_scoreboard[0] == 1);

    // Once the earlier write commits, the same TMEMRD issues: the ELIG after
    // the clear admits it, the next step picks, the one after publishes
    // (spec §4.3, §8).
    f.scoreboard.seed_next();
    f.scoreboard.clear_pending(0, 5);
    f.scoreboard.commit();

    f.step();  // ELIG admits (the stale SCOREBOARD verdict is counted once more)
    f.step();  // SELECT picks
    REQUIRE(f.scheduler->current_act_output().has_value());
    f.step();  // ACT

    REQUIRE(f.scheduler->current_output().has_value());
    REQUIRE(f.scheduler->current_output()->decoded.type == InstructionType::TMEM_READ);
    REQUIRE(f.stats.warp_stall_scoreboard[0] == 2);
}

TEST_CASE("WarpScheduler: TWAIT stalls on a nonzero outstanding-tensor counter and is "
          "consumed at issue once it clears",
          "[scheduler][scoreboard][tensor]") {
    // Spec §2.5/§4.3: TWAIT is a per-warp issue-stage gate on the warp's own
    // outstanding-tensor counter (v1 threshold always 0), handled exactly
    // like BARRIER's issue-consumed path -- occupies the issue slot when
    // eligible but produces no dispatch output.
    SchedulerFixture f(1);

    f.scoreboard.seed_next();
    f.scoreboard.increment_outstanding_tensor(0);
    f.scoreboard.commit();

    f.load_and_push(0, 0, encode_twait());

    f.step();  // ELIG judges the counter (AT_TWAIT verdict)
    f.step();  // SELECT counts the hold
    REQUIRE_FALSE(f.scheduler->current_output().has_value());
    REQUIRE(f.stats.twait_stall_cycles == 1);
    REQUIRE(f.stats.total_instructions_issued == 0);

    // The counter clears at a committed cycle C: the ELIG at C admits the
    // TWAIT and it is picked at C+1 (spec §4.3, §2.5).
    f.scoreboard.seed_next();
    f.scoreboard.decrement_outstanding_tensor(0);
    f.scoreboard.commit();

    f.step();  // ELIG admits
    REQUIRE(f.stats.total_instructions_issued == 0);
    f.step();  // SELECT consumes it

    // Consumed scheduler-side: no dispatch output, but the instruction
    // retired (buffer popped, instruction count advanced).
    REQUIRE_FALSE(f.scheduler->current_act_output().has_value());
    REQUIRE_FALSE(f.scheduler->current_output().has_value());
    REQUIRE(f.warps[0].instr_buffer.is_empty());
    REQUIRE(f.stats.total_instructions_issued == 1);
    f.step();  // no face record follows an issue-consumed op
    REQUIRE_FALSE(f.scheduler->current_output().has_value());
}

TEST_CASE("WarpScheduler: tensor-FIFO occupancy gate refuses TMMA issue when the FIFO is full",
          "[scheduler][tensor]") {
    // Spec §4.3: a direct clone of the LDST FIFO-occupancy gate (event-driven
    // in-flight accounting, no separate travel-window countdown), with the
    // occupancy margin: a candidate is refused when population + margin >
    // depth, margin 1 when this cycle's pick popped the candidate's own warp
    // (or took the tensor path), 2 otherwise. Wire a real depth-2 TensorUnit;
    // since this scheduler-only fixture never wires opcoll (nothing ever
    // drains into the TensorUnit's own FIFO -- current_fifo_pushes() stays 0
    // forever), every issued TMMA stays in transit: the first two are admitted
    // (0 + 2 <= 2, then 1 + 1 <= 2 behind the own-warp pick) and the third is
    // refused (2 + 1 > 2, and 2 + 2 > 2 on every later judgement).
    SchedulerFixture f(1);
    TensorUnit tensor_unit(/*array_dim=*/16, /*fifo_depth=*/2, f.stats,
                           /*num_banks=*/32);
    f.scheduler->set_tensor_unit(&tensor_unit);

    f.load_and_push(0, 0, encode_tmma_lo(5, 6, 1));
    f.load_and_push(0, 4, encode_tmma_lo(5, 6, 2));

    f.step();  // ELIG: the first TMMA is admitted
    f.step();  // SELECT picks it; ELIG admits the second behind the own-warp pick
    f.load_and_push(0, 8, encode_tmma_lo(5, 6, 3));  // the buffer is depth 2
    f.step();  // ACT publishes the first; SELECT picks the second; ELIG refuses the third
    REQUIRE(f.scheduler->current_output().has_value());
    REQUIRE(f.scheduler->current_output()->decoded.type == InstructionType::TMMA);
    REQUIRE(f.scheduler->current_output()->pc == 0);
    REQUIRE(f.stats.tensor_fifo_full_stall_cycles == 0);

    f.step();  // ACT publishes the second; SELECT counts the refusal
    REQUIRE(f.scheduler->current_output().has_value());
    REQUIRE(f.scheduler->current_output()->pc == 4);
    REQUIRE(f.stats.tensor_fifo_full_stall_cycles == 1);
    REQUIRE(f.scheduler->current_diagnostics()[0]
            == SchedulerIssueOutcome::UNIT_BUSY_TENSOR);

    f.step();
    REQUIRE_FALSE(f.scheduler->current_output().has_value());
    REQUIRE(f.stats.tensor_fifo_full_stall_cycles == 2);
    REQUIRE(f.stats.total_instructions_issued == 2);
}

TEST_CASE("WarpScheduler: stalls a WAW hazard to keep same-register writeback in order",
          "[scheduler][timing]") {
    // Pathological intra-warp WAW: two instructions write the SAME destination
    // register, and the second one's source operands are clear -- so the RAW
    // source checks all pass and only a destination-register check can catch
    // it. Execution-unit latencies are asymmetric: MUL's evaluate->writeback
    // offset is 15, ALU's is 8 (spec §4.7). Without the WAW gate the
    // scheduler would issue
    //
    //   evaluation E:    MUL  x5, x1, x2     (writeback at E + 15)
    //   evaluation E+1:  ADDI x5, x0, 99     (writeback at E + 9)
    //
    // back-to-back, and the ALU result would reach the writeback arbiter six
    // cycles BEFORE the MUL -- the MUL would then clobber x5, so the older
    // instruction's write lands last (out-of-order writeback). The WAW gate
    // must hold the ADDI until the MUL's write commits (spec §8).
    SchedulerFixture f(1);

    // The MUL x5, x1, x2 issues freely (x1/x2 not pending): judged at step 1,
    // picked at step 2 -- which marks x5 pending for the warp -- and on the
    // face at step 3.
    f.load_and_push(0, 0, MUL(5, 1, 2));

    f.step();
    f.step();
    REQUIRE(f.scoreboard.current_pending(0, 5));
    f.step();
    REQUIRE(f.scheduler->current_output().has_value());
    REQUIRE(f.scheduler->current_output()->pc == 0);

    // ADDI x5, x0, 99 -- writes x5 (still pending) but reads only x0. Pure
    // WAW: a source-only scoreboard check would let it through. It must be
    // judged SCOREBOARD and counted at the following SELECT.
    f.load_and_push(0, 4, ADDI(5, 0, 99));

    f.step();  // ELIG judges the WAW
    f.step();  // SELECT counts it
    REQUIRE_FALSE(f.scheduler->current_output().has_value());
    REQUIRE(f.scheduler->current_diagnostics()[0]
            == SchedulerIssueOutcome::SCOREBOARD);
    REQUIRE(f.stats.warp_stall_scoreboard[0] == 1);

    // x5 still pending -- the stall is a standing gate re-judged every
    // cycle, not a one-shot verdict cached from the first judgement.
    f.step();
    REQUIRE_FALSE(f.scheduler->current_output().has_value());
    REQUIRE(f.stats.warp_stall_scoreboard[0] == 2);

    // The MUL's write commits -- the writeback arbiter clears x5.
    f.scoreboard.seed_next();
    f.scoreboard.clear_pending(0, 5);
    f.scoreboard.commit();

    // With the prior write retired the ELIG admits the ADDI (its stale
    // refusal is counted once more at that step's SELECT), the next step
    // picks it and the one after publishes it -- strictly after the MUL, so
    // the two writes to x5 retire in program order.
    f.step();
    REQUIRE(f.stats.warp_stall_scoreboard[0] == 3);
    f.step();
    REQUIRE(f.scheduler->current_diagnostics()[0]
            == SchedulerIssueOutcome::ISSUED);
    REQUIRE(f.stats.total_instructions_issued == 2);
    f.step();
    REQUIRE(f.scheduler->current_output().has_value());
    REQUIRE(f.scheduler->current_output()->pc == 4);
    REQUIRE(f.stats.warp_stall_scoreboard[0] == 3);
}

TEST_CASE("WarpScheduler: stalls on writeback-bitmap contention", "[scheduler]") {
    // The scheduler refuses to issue a fixed-latency op whose predicted
    // writeback cycle is already claimed in the bitmap. Reserve the ALU
    // writeback slot for this cycle's issue, then verify a writing ALU op
    // cannot issue (its offset-0 reservation collides).
    SchedulerFixture f(1);
    f.load_and_push(0, 0, ADDI(5, 0, 42)); // ALU op, writes x5

    // test_reserve_writeback_slot stamps writeback_bitmap_[head + offset]
    // pre-evaluate. evaluate() first clears the old head and advances
    // bitmap_head_ by 1, then the ELIG rank checks writeback_bitmap_[head +
    // 8] for an ALU op (the ALU evaluate->writeback offset is 8, spec §4.7:
    // the four REGISTERED issue-path edges, three pipe boundaries and the
    // unit->arbiter edge). Reserving at offset 9 here lands exactly on
    // (post-advance head) + 8, so the verdict sees the collision; the SELECT
    // one step later counts it.
    f.scheduler->seed_next();
    f.scheduler->test_reserve_writeback_slot(ExecUnit::ALU, 9);

    f.step();  // ELIG refuses (WRITEBACK_CONTENTION verdict)
    f.step();  // SELECT counts the refusal

    REQUIRE_FALSE(f.scheduler->current_act_output().has_value());
    REQUIRE_FALSE(f.scheduler->current_output().has_value());
    REQUIRE(f.stats.warp_stall_unit_busy[0] == 1);
    REQUIRE(f.stats.scheduler_writeback_contention_stall_cycles[
                static_cast<size_t>(ExecUnit::ALU)] == 1);
}

TEST_CASE("WarpScheduler: multiply writeback bitmap uses configured pipeline depth",
          "[scheduler]") {
    // The multiply pipeline depth is a SimConfig parameter. The scheduler's
    // binding writeback bitmap must therefore reserve/check the configured
    // multiply offset, not the default-depth constant.
    constexpr uint32_t kConfiguredMulStages = 5;
    SchedulerFixture f(1, kConfiguredMulStages);
    f.load_and_push(0, 0, MUL(5, 1, 2));

    const uint32_t runtime_offset = compute_issue_to_writeback_offset(
        ExecUnit::MULTIPLY, kConfiguredMulStages, kNumMultiplyLanes);
    // Spec §4.7: stages + the four REGISTERED issue-path edges + the lane
    // drain tail.
    REQUIRE(runtime_offset ==
            kConfiguredMulStages + kIssuePathEdges +
            (compute_multiply_drain_groups(kNumMultiplyLanes) - 1));
    REQUIRE(runtime_offset !=
            kIssueToWritebackOffset[exec_unit_index(ExecUnit::MULTIPLY)]);

    // test_reserve_writeback_slot stamps writeback_bitmap_[head + offset]
    // before evaluate() advances the head. Reserve at +1 relative to the
    // runtime issue offset so the post-advance ELIG rank sees the collision;
    // the SELECT one step later counts it.
    f.scheduler->seed_next();
    f.scheduler->test_reserve_writeback_slot(ExecUnit::MULTIPLY,
                                             runtime_offset + 1);

    f.step();  // ELIG refuses
    f.step();  // SELECT counts

    REQUIRE_FALSE(f.scheduler->current_act_output().has_value());
    REQUIRE_FALSE(f.scheduler->current_output().has_value());
    REQUIRE(f.stats.warp_stall_unit_busy[0] == 1);
    REQUIRE(f.stats.scheduler_writeback_contention_stall_cycles[
                static_cast<size_t>(ExecUnit::MULTIPLY)] == 1);
}

TEST_CASE("WarpScheduler: stalls when iterative target unit busy", "[scheduler]") {
    // An iterative unit (DIVIDE) occupied by an in-flight op cannot accept a
    // new one. The structural-hazard countdown unit_busy_ models this; arm it
    // directly via the test hook.
    SchedulerFixture f(1);
    f.load_and_push(0, 0, DIV(5, 1, 2)); // DIV -> DivideUnit

    // Arm the DIVIDE countdown. evaluate() decrements it once at the top, so
    // arm with 2 to leave it at 1 (still > 0) when the ELIG rank reads it:
    // that evaluation alone is refused (spec §4.3), and the refusal is
    // counted at the following SELECT.
    f.scheduler->seed_next();
    f.scheduler->test_set_unit_busy(ExecUnit::DIVIDE, 2);

    f.step();  // ELIG refuses
    f.step();  // SELECT counts

    REQUIRE_FALSE(f.scheduler->current_act_output().has_value());
    REQUIRE_FALSE(f.scheduler->current_output().has_value());
    REQUIRE(f.stats.warp_stall_unit_busy[0] == 1);
    REQUIRE(f.stats.scheduler_unit_busy_stall_cycles[
                static_cast<size_t>(ExecUnit::DIVIDE)] == 1);

    REQUIRE(f.scheduler->current_diagnostics()[0]
            == SchedulerIssueOutcome::UNIT_BUSY_DIVIDE);
}

TEST_CASE("WarpScheduler: consecutive SFU issues are spaced by the SFU occupancy",
          "[scheduler][sfu]") {
    // Spec §4.3/§2.3.4: the SFU carries a single busy slot; the scheduler arms
    // unit_busy_[SFU] to the runtime occupancy (compute_sfu_occupancy = 24 at
    // the default 2 lanes) on issue, and refuses a second SFU/TLOOKUP issue
    // (UNIT_BUSY_SFU) until that countdown elapses. This binds the issue-side
    // structural hazard at the scheduler — distinct from the unit-level
    // current_busy() gate tested in test_timing_components.cpp.
    //
    // Self-check: fails if unit_busy_[SFU] is never armed (second op would
    // issue immediately) or armed to a wrong value (the measured gap would not
    // equal the occupancy). A 0-cycle stub trips the "issues immediately"
    // branch on the very next step.
    SchedulerFixture f(1);
    // rs1 = x0 so neither op has a scoreboard dependency (no writeback runs in
    // this fixture, so a real rs1 could stay pending forever).
    f.load_and_push(0, 0, encode_tlookup(5, 0, 0));
    f.load_and_push(0, 4, encode_tlookup(6, 0, 0));

    // The first TLOOKUP is judged at step 1 and picked at step 2, which arms
    // unit_busy_[SFU] with the spacing minus one (the ELIG of that same
    // evaluate already reads it).
    f.step();
    f.step();
    REQUIRE(f.scheduler->current_act_output().has_value());
    REQUIRE(f.scheduler->current_act_output()->decoded.rd == 5);
    REQUIRE(f.scheduler->current_diagnostics()[0] == SchedulerIssueOutcome::ISSUED);

    // Subsequent steps: the second TLOOKUP must be blocked with UNIT_BUSY_SFU
    // until the countdown clears, then issue. The spacing is
    // evaluation-to-evaluation (spec §4.3), so the two picks are exactly the
    // occupancy apart as well. Measure the gap between the picks.
    const uint32_t expected_gap = compute_sfu_occupancy(kNumSfuLanes);  // 24
    uint32_t stall_cycles = 0;
    bool second_issued = false;
    for (uint32_t step = 1; step <= expected_gap + 4; ++step) {
        f.step();
        const auto diag = f.scheduler->current_diagnostics()[0];
        const auto& act = f.scheduler->current_act_output();
        if (act.has_value() && act->decoded.rd == 6 &&
            diag == SchedulerIssueOutcome::ISSUED) {
            second_issued = true;
            REQUIRE(step == expected_gap);  // spaced by exactly the occupancy
            break;
        }
        REQUIRE(diag == SchedulerIssueOutcome::UNIT_BUSY_SFU);
        ++stall_cycles;
    }
    REQUIRE(second_issued);
    REQUIRE(stall_cycles == expected_gap - 1);
}

TEST_CASE("WarpScheduler: round-robin fairness across warps", "[scheduler]") {
    SchedulerFixture f(4);

    // Load instructions for all 4 warps
    for (uint32_t w = 0; w < 4; ++w) {
        f.load_and_push(w, 0, ADDI(5, 0, static_cast<int32_t>(w + 1)));
    }

    // Every warp is judged at step 1; with four ready warps one is picked per
    // cycle from step 2 on, and each pick reaches the face two steps later
    // (spec §4.3). Six steps therefore present all four warps.
    std::array<uint32_t, 4> issued_warps{};
    uint32_t issued = 0;
    for (uint32_t i = 0; i < 6; ++i) {
        f.step();
        const auto& out = f.scheduler->current_output();
        REQUIRE(out.has_value() == (i >= 2));
        if (out.has_value()) issued_warps[issued++] = out->warp_id;
    }
    REQUIRE(issued == 4);

    // All 4 warps should have been issued. The exact order depends on the
    // initial rr_pointer, but all should appear.
    std::array<bool, 4> seen{};
    for (uint32_t i = 0; i < 4; ++i) {
        seen[issued_warps[i]] = true;
    }
    for (uint32_t i = 0; i < 4; ++i) {
        REQUIRE(seen[i]);
    }
}

TEST_CASE("WarpScheduler: diagnostics mark issued and ready_not_selected warps", "[scheduler]") {
    SchedulerFixture f(2);
    f.load_and_push(0, 0, ADDI(5, 0, 1));
    f.load_and_push(1, 0, ADDI(6, 0, 2));

    // Diagnostics are attributed at the SELECT (spec §4.3): step 1 judges
    // both warps, step 2 picks one and marks the other ready-not-selected.
    // The SELECT at tick c scans from pointer (phase + c - 1) mod 8, so at
    // phase 0 the pick at step 2 starts from warp 1.
    f.step();
    f.step();

    const auto& diag = f.scheduler->current_diagnostics();
    REQUIRE(diag[1] == SchedulerIssueOutcome::ISSUED);
    REQUIRE(diag[0] == SchedulerIssueOutcome::READY_NOT_SELECTED);
}

TEST_CASE("WarpScheduler: sets scoreboard pending on issue", "[scheduler]") {
    SchedulerFixture f(1);
    f.load_and_push(0, 0, ADDI(5, 0, 42)); // rd=5

    // The pending bit is set at the pick (step 2) and visible the cycle after
    // (spec §8).
    f.step();
    REQUIRE_FALSE(f.scoreboard.current_pending(0, 5));
    f.step();
    REQUIRE(f.scoreboard.current_pending(0, 5));
}

TEST_CASE("WarpScheduler: RR pointer advances even when idle", "[scheduler]") {
    SchedulerFixture f(4);
    // No instructions in any buffer

    f.step();

    REQUIRE_FALSE(f.scheduler->current_output().has_value());
    REQUIRE(f.stats.scheduler_idle_cycles == 1);

    // Now put instruction in warp 1 only -- should be found after RR wraps:
    // judged, picked, published.
    f.load_and_push(1, 0, ADDI(5, 0, 42));

    f.step();
    f.step();
    f.step();

    REQUIRE(f.scheduler->current_output().has_value());
    REQUIRE(f.scheduler->current_output()->warp_id == 1);
}

TEST_CASE("WarpScheduler: scoreboard-stalled warp becomes eligible next cycle when hazard clears",
          "[scheduler][timing]") {
    // Binds issue-stage eligibility to scoreboard state transitions. Existing
    // tests verify the initial stall in isolation — nothing asserts that the
    // *same* warp is admitted by the very next evaluation once the hazard
    // clears. Without this binding, a scheduler that cached an "ineligible"
    // verdict across cycles would still pass every other scheduler test.
    SchedulerFixture f(1);

    // Warp 0 reads x5 which is pending → judged SCOREBOARD at step 1,
    // counted at step 2.
    f.scoreboard.seed_next();
    f.scoreboard.set_pending(0, 5);
    f.scoreboard.commit();

    f.load_and_push(0, 0, ADDI(6, 5, 1));

    f.step();
    f.step();
    REQUIRE_FALSE(f.scheduler->current_output().has_value());
    REQUIRE(f.scheduler->current_diagnostics()[0] == SchedulerIssueOutcome::SCOREBOARD);
    REQUIRE(f.stats.total_instructions_issued == 0);

    // Between cycles: writeback clears the hazard.
    f.scoreboard.seed_next();
    f.scoreboard.clear_pending(0, 5);
    f.scoreboard.commit();

    // Same warp, same instruction at head — the ELIG that reads the cleared
    // bit admits it, the next SELECT picks it, the ACT after publishes it
    // (spec §4.3, §8).
    f.step();
    f.step();
    REQUIRE(f.scheduler->current_act_output().has_value());
    REQUIRE(f.scheduler->current_diagnostics()[0] == SchedulerIssueOutcome::ISSUED);
    REQUIRE(f.stats.total_instructions_issued == 1);
    f.step();
    REQUIRE(f.scheduler->current_output().has_value());
    REQUIRE(f.scheduler->current_output()->warp_id == 0);
}

TEST_CASE("WarpScheduler: fully-pipelined ALU issues one op per cycle",
          "[scheduler][timing]") {
    // ALU is a fully-pipelined unit, so it
    // has no structural input gate — its only issue limiter is the writeback
    // bitmap, which advances one slot per cycle and therefore frees a fresh
    // offset-0 entry every cycle. A bookkeeping bug that armed unit_busy_ for
    // ALU, or that failed to clear the elapsed bitmap slot, would cap ALU
    // throughput below 1/cycle. This pins the back-to-back-issue property
    // that fully-pipelined units must guarantee.
    SchedulerFixture f(1);
    constexpr uint32_t kCount = 8;

    // The fixture's instruction buffer is depth 2, so refill one entry per
    // cycle (modeling a steady frontend) rather than front-loading all 8.
    // The pipeline fills over the first two steps -- op i is judged at step
    // i+1 (the entry behind the head, spec §4.2's two-deep face), picked at
    // step i+2 and on the face at step i+3 -- and then sustains one pick per
    // step.
    for (uint32_t i = 0; i < kCount; ++i) {
        f.load_and_push(0, static_cast<uint32_t>(i * 4),
                        ADDI(static_cast<uint32_t>(5 + i), 0, i + 1));

        f.step();
        // Writeback clears the destination in the real machine; in
        // isolation, clear it here so the scoreboard never blocks a later op.
        f.scoreboard.seed_next();
        f.scoreboard.clear_pending(0, static_cast<RegIndex>(5 + i));
        f.scoreboard.commit();
        if (i >= 1) {
            REQUIRE(f.scheduler->current_act_output().has_value());
            REQUIRE(f.scheduler->current_act_output()->pc == (i - 1) * 4);
            REQUIRE(f.scheduler->current_diagnostics()[0]
                    == SchedulerIssueOutcome::ISSUED);
        }
        if (i >= 2) {
            REQUIRE(f.scheduler->current_output().has_value());
            REQUIRE(f.scheduler->current_output()->pc == (i - 2) * 4);
        }
    }
    REQUIRE(f.stats.total_instructions_issued == kCount - 1);
    f.step();  // the last op is picked
    REQUIRE(f.stats.total_instructions_issued == kCount);
    f.step();  // and published
    REQUIRE(f.scheduler->current_output().has_value());
    REQUIRE(f.scheduler->current_output()->pc == (kCount - 1) * 4);
}

TEST_CASE("WarpScheduler: BARRIER arrival parks the warp without dispatching",
          "[scheduler][barrier]") {
    // A BARRIER is consumed entirely scheduler-side at its pick (step 2): it
    // occupies the issue slot (counted as an instruction issued) but produces
    // no opcoll output and parks the warp by setting its arrived bit. A lone
    // resident warp then self-releases on the next cycle (the release
    // broadcast lands one cycle later).
    SchedulerFixture f(1);
    f.load_and_push(0, 0, encode_barrier());

    f.step();  // ELIG
    REQUIRE(f.stats.barrier_arrivals == 0);
    f.step();  // SELECT consumes the BARRIER
    REQUIRE_FALSE(f.scheduler->current_act_output().has_value());
    REQUIRE_FALSE(f.scheduler->current_output().has_value());
    REQUIRE(f.scheduler->current_diagnostics()[0] == SchedulerIssueOutcome::AT_BARRIER);
    REQUIRE(f.scheduler->current_barrier_arrived()[0]);
    REQUIRE(f.stats.barrier_arrivals == 1);
    REQUIRE(f.stats.total_instructions_issued == 1);
    REQUIRE(f.stats.barrier_releases == 0);

    // Next cycle: arrived_count (1) == active_count (1) -> release.
    f.step();
    REQUIRE(f.stats.barrier_releases == 1);
    REQUIRE_FALSE(f.scheduler->current_barrier_arrived()[0]);
}

TEST_CASE("WarpScheduler: BARRIER blocks all warps until the last arrives, then releases",
          "[scheduler][barrier]") {
    // Two warps each run [BARRIER; ADDI]. Issue is single-warp-per-cycle, so the
    // warps arrive one per cycle; the first arriver must be held (its post-
    // barrier ADDI must NOT issue) until the second arrives, after which the
    // release broadcast frees both and a released warp resumes issuing.
    SchedulerFixture f(2);
    for (uint32_t w = 0; w < 2; ++w) {
        f.load_and_push(w, 0, encode_barrier());
        f.load_and_push(w, 4, ADDI(5, 0, 7));
    }

    // Step 1: both BARRIERs are judged; nothing is consumed yet.
    f.step();
    REQUIRE(f.stats.barrier_arrivals == 0);

    // Step 2: one warp arrives; no release; no dispatch (arrival != dispatch).
    f.step();
    REQUIRE(f.stats.barrier_arrivals == 1);
    REQUIRE(f.stats.barrier_releases == 0);
    REQUIRE(f.arrived_count() == 1);
    REQUIRE_FALSE(f.scheduler->current_output().has_value());

    // Step 3: the second warp arrives; the first stays parked (no post-barrier
    // ADDI escapes).
    f.step();
    REQUIRE(f.stats.barrier_arrivals == 2);
    REQUIRE(f.stats.barrier_releases == 0);
    REQUIRE(f.arrived_count() == 2);
    REQUIRE_FALSE(f.scheduler->current_output().has_value());

    // Step 4: all arrived -> release clears every arrived bit, and a released
    // warp immediately resumes issuing: its post-barrier ADDI (judged behind
    // the BARRIER's pick) is picked this very cycle and is on the face at
    // step 5.
    f.step();
    REQUIRE(f.stats.barrier_releases == 1);
    REQUIRE(f.arrived_count() == 0);
    REQUIRE(f.scheduler->current_act_output().has_value());
    REQUIRE(f.scheduler->current_act_output()->decoded.type == InstructionType::ALU_I);
    REQUIRE(f.stats.total_instructions_issued == 3);  // 2 BARRIER + 1 ADDI
    f.step();
    REQUIRE(f.scheduler->current_output().has_value());
    REQUIRE(f.scheduler->current_output()->decoded.type == InstructionType::ALU_I);
}

TEST_CASE("WarpScheduler: BARRIER re-arms across a loop (consecutive barriers)",
          "[scheduler][barrier]") {
    // Two consecutive barriers per warp. The single fill(false) at release lets
    // a just-released warp re-arm into a FRESH wave without being miscounted
    // into the wave it left, so the second barrier produces a second release.
    SchedulerFixture f(2);
    for (uint32_t w = 0; w < 2; ++w) {
        f.load_and_push(w, 0, encode_barrier());
        f.load_and_push(w, 4, encode_barrier());
    }

    f.step();  // both first BARRIERs are judged
    f.step();  // warp A arrives at barrier #1
    f.step();  // warp B arrives at barrier #1 (both arrived)
    f.step();  // release #1; a released warp re-arrives at barrier #2 this cycle
    REQUIRE(f.stats.barrier_releases == 1);
    REQUIRE(f.stats.barrier_arrivals == 3);

    f.step();  // the remaining warp re-arrives at barrier #2 (both arrived)
    f.step();  // release #2
    REQUIRE(f.stats.barrier_releases == 2);
    REQUIRE(f.stats.barrier_arrivals == 4);
    REQUIRE(f.arrived_count() == 0);
}

TEST_CASE("WarpScheduler: a retired warp does not deadlock the barrier",
          "[scheduler][barrier]") {
    // The release target is the number of RESIDENT (active_) warps. A warp that
    // has retired (ECALL -> active_ false) drops out of that count, so a barrier
    // reached only by the still-resident warps still releases — it does not hang
    // waiting for the exited warp.
    SchedulerFixture f(2);
    f.warps[1].active_.initialize(false);  // warp 1 already retired
    f.load_and_push(0, 0, encode_barrier());

    f.step();  // judged
    f.step();  // consumed: the warp arrives
    REQUIRE(f.stats.barrier_arrivals == 1);
    REQUIRE(f.arrived_count() == 1);
    REQUIRE(f.stats.barrier_releases == 0);

    f.step();  // arrived (1) == active (1) -> release, no deadlock
    REQUIRE(f.stats.barrier_releases == 1);
    REQUIRE(f.arrived_count() == 0);
}

// ---------------------------------------------------------------------------
// Barrier writeback-stall freeze (spec §4.9 "Writeback-stall freeze", §4.3).
//
// The arrival, park, and release logic all live after the scheduler's
// writeback-stall early-return and ride the same gated commit(), so on a
// frozen cycle the barrier state neither mutates nor latches -- it freezes in
// lockstep with the rest of the issue stage and re-evaluates identically once
// the freeze clears.
//
// These tests drive the *real* registered stall the scheduler samples
// (WritebackArbiter::current_writeback_stalled()), not a synthetic flag: a
// QueuedWritebackSource load presenting a result while a fixed-latency source
// is also ready is exactly the load-preempts-a-due-fixed-writeback condition
// that is the sole stall source (spec §4.7). The stall is REGISTERED, so the
// arbitration event and the frozen cycle are one cycle apart: the collision at
// cycle N freezes the domain at cycle N+1. The harness therefore takes the
// EVENT cycle as its argument and asserts the freeze on the following cycle,
// which is where every scheduler-side expectation below sits.
//
// These tests would still fail if the timing gate were removed -- the barrier
// arrival/release counters are scheduler-owned Stats, not values the functional
// oracle pre-populates, so nothing carries them; and each frozen cycle is
// followed by a running cycle on which the same evaluation fires, so a
// zero-cycle freeze would move both observations one cycle earlier and trip the
// frozen-cycle block.
// ---------------------------------------------------------------------------
namespace {
// Wires a real WritebackArbiter into the scheduler and exposes a single-cycle
// stepper. Its argument raises the arbitration EVENT on this cycle (a
// QueuedWritebackSource load preempting a ready fixed source); the freeze that
// event registers lands on the NEXT cycle. Mirrors the per-tick ordering of
// SchedulerFixture::step(), with the arbiter sequenced first.
struct BarrierStallHarness {
    SchedulerFixture& f;
    Stats arb_stats;
    Scoreboard arb_scoreboard;
    WritebackArbiter arbiter{arb_scoreboard, arb_stats};
    QueuedWritebackSource ldst_src{ExecUnit::LDST};
    QueuedWritebackSource fixed_src{ExecUnit::ALU};
    // The freeze the NEXT run_cycle() must observe: the registered stall
    // reports the previous cycle's equation.
    bool freeze_pending = false;

    explicit BarrierStallHarness(SchedulerFixture& fixture) : f(fixture) {
        // First-registered LDST source wins the port; the fixed source is the
        // displaced due writeback -> the arbiter raises the stall equation.
        arbiter.add_source(&ldst_src);
        arbiter.add_source(&fixed_src);
        f.scheduler->set_writeback_arbiter(&arbiter);
    }

    // `collide` raises the arbitration event on THIS cycle. Returns after a
    // full tick; the freeze it produces is asserted on the next call.
    void run_cycle(bool collide) {
        if (collide) {
            // dest_reg 0 => the arbiter's consume_result() clears no scoreboard
            // entry, keeping the harness's arbiter side-effect-free.
            WritebackEntry load;
            load.valid = true;
            load.dest_reg = 0;
            ldst_src.enqueue(load);
            WritebackEntry fixed;
            fixed.valid = true;
            fixed.dest_reg = 0;
            fixed_src.enqueue(fixed);
        }
        const uint64_t preempts_before = arb_stats.fixed_writeback_preempted_cycles;
        const uint64_t frozen_before = arb_stats.writeback_frozen_cycles;
        arbiter.evaluate();
        // Bind both halves of the split: the EVENT counter moves on the
        // collision cycle, the FROZEN counter on the cycle after it, and the
        // registered stall the scheduler is about to sample carries the
        // previous cycle's equation -- not this cycle's.
        REQUIRE(arb_stats.fixed_writeback_preempted_cycles
                == preempts_before + (collide ? 1u : 0u));
        REQUIRE(arb_stats.writeback_frozen_cycles
                == frozen_before + (freeze_pending ? 1u : 0u));
        REQUIRE(arbiter.current_writeback_stalled() == freeze_pending);
        f.scoreboard.seed_next();
        f.scheduler->evaluate();
        f.scheduler->commit();
        arbiter.commit();
        f.commit_buffers();
        f.scoreboard.commit();
        freeze_pending = collide;
    }
};
} // namespace

TEST_CASE("WarpScheduler: BARRIER arrival freezes on a writeback-stalled cycle",
          "[scheduler][barrier]") {
    // (a) Arrival frozen. A warp whose head is a BARRIER must NOT latch its
    // arrival on a frozen cycle: no arrived bit, no issue counted, buffer not
    // popped. The very next running cycle re-evaluates identically and the
    // arrival proceeds. If the writeback-stall early-return were removed, the
    // arrival would fire on the frozen cycle and the first block would fail.
    SchedulerFixture f(1);
    BarrierStallHarness h(f);
    f.load_and_push(0, 0, encode_barrier());

    // The arbitration event fires on the cycle the ELIG rank judges the
    // BARRIER (a judgement consumes nothing), so the freeze it registers
    // lands on the cycle the SELECT rank would consume it.
    h.run_cycle(true);
    REQUIRE(f.stats.total_instructions_issued == 0);
    REQUIRE(f.stats.barrier_arrivals == 0);

    // Frozen cycle: the arrival must freeze.
    h.run_cycle(false);
    REQUIRE(f.stats.barrier_arrivals == 0);
    REQUIRE(f.stats.total_instructions_issued == 0);
    REQUIRE(f.arrived_count() == 0);
    REQUIRE_FALSE(f.scheduler->current_barrier_arrived()[0]);
    // Buffer head untouched -- the BARRIER was not consumed.
    REQUIRE_FALSE(f.warps[0].instr_buffer.is_empty());
    REQUIRE(f.warps[0].instr_buffer.front().decoded.type
            == InstructionType::BARRIER);

    // First running cycle: the arrival proceeds exactly as it would have.
    h.run_cycle(false);
    REQUIRE(f.stats.barrier_arrivals == 1);
    REQUIRE(f.stats.total_instructions_issued == 1);
    REQUIRE(f.arrived_count() == 1);
    REQUIRE(f.scheduler->current_barrier_arrived()[0]);
    REQUIRE(f.warps[0].instr_buffer.is_empty());
}

TEST_CASE("WarpScheduler: BARRIER release freezes on a writeback-stalled cycle",
          "[scheduler][barrier]") {
    // (b) Release frozen. With the lone resident warp's arrived bit set, the
    // release broadcast is due the following cycle. If that cycle is frozen,
    // the release must NOT fire (arrived bit stays set, barrier_releases
    // unchanged); it fires on the first running cycle instead. If the
    // writeback-stall early-return were removed, the release would fire on the
    // frozen cycle and the middle block would fail.
    SchedulerFixture f(1);
    f.load_and_push(0, 0, encode_barrier());
    BarrierStallHarness h(f);

    // Cycle 1 (running): the ELIG rank judges the BARRIER.
    h.run_cycle(false);
    REQUIRE(f.stats.barrier_arrivals == 0);

    // Cycle 2 (running, and the arbitration-event cycle): the warp arrives; a
    // lone resident warp releases the following cycle -- which the collision
    // has just made the frozen one.
    h.run_cycle(true);
    REQUIRE(f.stats.barrier_arrivals == 1);
    REQUIRE(f.arrived_count() == 1);
    REQUIRE(f.stats.barrier_releases == 0);

    // Cycle 3 (frozen): the release that would otherwise fire this cycle must
    // be frozen -- committed arrived state is unchanged and no broadcast fires.
    h.run_cycle(false);
    REQUIRE(f.stats.barrier_releases == 0);
    REQUIRE(f.arrived_count() == 1);
    REQUIRE(f.scheduler->current_barrier_arrived()[0]);
    REQUIRE(f.stats.total_instructions_issued == 1);

    // Cycle 4 (running): the frozen release re-evaluates identically and fires.
    h.run_cycle(false);
    REQUIRE(f.stats.barrier_releases == 1);
    REQUIRE(f.arrived_count() == 0);
    REQUIRE_FALSE(f.scheduler->current_barrier_arrived()[0]);
}

// SHLD rd, imm(rs1) — custom-2 funct3=0x2, the shared-memory word load.
static uint32_t encode_shld(uint32_t rd, uint32_t rs1, int32_t imm) {
    return i_type(imm, rs1, isa::FUNCT3_SHW, rd, isa::OP_SHLD);
}

// Step until the scheduler's committed output carries `type`, or `bound`
// steps elapse without it.
static bool step_until_issued(SchedulerFixture& f, InstructionType type,
                              uint32_t bound) {
    for (uint32_t i = 0; i < bound; ++i) {
        f.step();
        const auto& out = f.scheduler->current_output();
        if (out.has_value() && out->decoded.type == type) return true;
    }
    return false;
}

// Per-path occupancy accounting (spec §4.3). Depth-2 FIFOs on a fixture with
// no operand collector, so nothing ever drains into the LdStUnit: one issued
// op puts ITS path at its refusal point for the rest of the test, because a
// candidate is refused when population + margin > depth and the margin is 2
// for any judgement not made beside a pick of the candidate's own warp (or
// of the same path). At 32 AGUs the addr-gen accept cadence is one cycle, so
// no spacing countdown is armed; the bound of 8 steps covers the three-rank
// issue latency with margin.
TEST_CASE("WarpScheduler: per-path occupancy -- a global address path at its "
          "refusal point does not refuse a shared-memory op",
          "[scheduler][ldst]") {
    SchedulerFixture f(1);
    LdStUnit ldst(/*num_ldst_units=*/32, /*fifo_depth=*/2,
                  /*shared_fifo_depth=*/2, f.stats);
    f.scheduler->set_dependencies(&f.scoreboard, &f.branch_tracker, &ldst);

    f.load_and_push(0, 0, LW(5, 0, 0));
    f.load_and_push(0, 4, encode_shld(6, 0, 0));

    // The global op issues (0 + 2 <= 2) and holds the global path at its
    // refusal point (1 in transit, cap 2, margin 2).
    REQUIRE(step_until_issued(f, InstructionType::LOAD, 4));

    // The shared op follows: a global-path population charged against the
    // shared path would refuse it forever.
    REQUIRE(step_until_issued(f, InstructionType::SHARED_LOAD, 8));
    REQUIRE(f.stats.scheduler_ldst_fifo_full_stall_cycles == 0);

    // The shared path is now at its refusal point in its own right: a second
    // shared op is refused by the shared gate (1 + 2 > 2).
    f.load_and_push(0, 8, encode_shld(7, 0, 0));
    REQUIRE_FALSE(step_until_issued(f, InstructionType::SHARED_LOAD, 8));
    REQUIRE(f.stats.scheduler_ldst_fifo_full_stall_cycles > 0);
}

TEST_CASE("WarpScheduler: per-path occupancy -- a shared-memory path at its "
          "refusal point does not refuse a global op",
          "[scheduler][ldst]") {
    SchedulerFixture f(1);
    LdStUnit ldst(/*num_ldst_units=*/32, /*fifo_depth=*/2,
                  /*shared_fifo_depth=*/2, f.stats);
    f.scheduler->set_dependencies(&f.scoreboard, &f.branch_tracker, &ldst);

    f.load_and_push(0, 0, encode_shld(6, 0, 0));
    f.load_and_push(0, 4, LW(5, 0, 0));

    // The shared op issues and holds the shared path at its refusal point
    // (1 in transit, cap 2, margin 2).
    REQUIRE(step_until_issued(f, InstructionType::SHARED_LOAD, 4));

    // The global op follows.
    REQUIRE(step_until_issued(f, InstructionType::LOAD, 8));
    REQUIRE(f.stats.scheduler_ldst_fifo_full_stall_cycles == 0);

    // The global path is now at its refusal point in its own right: a second
    // global op is refused by the global gate (1 + 2 > 2).
    f.load_and_push(0, 8, LW(7, 0, 0));
    REQUIRE_FALSE(step_until_issued(f, InstructionType::LOAD, 8));
    REQUIRE(f.stats.scheduler_ldst_fifo_full_stall_cycles > 0);
}

// ===========================================================================
// The scratchpad store-path gates (spec §4.3 / §4.9 / §5.7): a real
// SharedMemoryUnit is wired to the scheduler and driven beside it, so the two
// committed-state reads the scheduler makes -- the unit's completion total and
// its store-path quiescence -- carry real values.
// ===========================================================================

namespace {

// A stand-alone SharedMemoryUnit plus the cross-stage FIFO it pops from, ticked
// in the production order relative to the scheduler (unit first, then the
// scheduler reads its committed state).
struct SmemSide {
    Stats stats;
    RegFifo<AddrGenFIFOEntry> fifo;
    SharedMemoryUnit unit{/*num_banks=*/16, /*bram_latency_cycles=*/1, stats};

    SmemSide() { unit.set_shared_mem_fifo(&fifo); }

    // A contiguous 32-lane SHST: a fast store (2 phases at 16 banks).
    void queue_store() {
        AddrGenFIFOEntry e;
        e.valid = true;
        e.warp_id = 1;
        e.trace.warp_id = 1;
        e.trace.is_shared_store = true;
        e.trace.active_mask = 0xFFFFFFFFu;
        for (uint32_t l = 0; l < WARP_SIZE; ++l) e.trace.mem_addresses[l] = l * 4;
        fifo.stage_push(e);
        fifo.commit();
    }

    void tick() {
        unit.seed_next();
        unit.evaluate();
        unit.commit();
        fifo.commit();
    }
};

uint32_t encode_shst(uint32_t rs2, uint32_t rs1, int32_t imm) {
    return s_type(imm, rs2, rs1, isa::FUNCT3_SHW, isa::OP_SHST);
}

}  // namespace

TEST_CASE("WarpScheduler: the shared-store RAW gate holds a TMMA until the "
          "scratchpad store path is quiescent",
          "[scheduler][tensor][smem]") {
    // Spec §5.7 (same-warp staging RAW) / §4.3: a TMMA is ineligible while
    // the SharedMemoryUnit's store path is not quiescent -- here a queued
    // SHST from another warp, then its service, then the landing cycle after
    // it. Every refused scan reports SMEM_STORE_DRAIN and counts one
    // smem_store_drain_stall_cycles; the TMMA issues on the first scan that
    // reads the path quiescent. A scheduler without the gate issues on the
    // first scan and never counts.
    SchedulerFixture f(1);
    SmemSide smem;
    f.scheduler->set_shared_mem_unit(&smem.unit);

    // The SHST issues through the scheduler (so its in-transit count sees
    // one shared op outstanding) and is then delivered into the unit's queue
    // by hand, standing in for the address-generation walk. The TMMA behind
    // it is judged at the SHST's pick (step 2) against the in-transit term
    // and refused; that first refusal is counted at step 3, the SHST's face
    // cycle.
    f.load_and_push(0, 0, encode_shst(/*rs2=*/5, /*rs1=*/0, 0));
    f.load_and_push(0, 4, encode_tmma_lo(5, 6, 1));
    REQUIRE(step_until_issued(f, InstructionType::SHARED_STORE, 3));
    REQUIRE(f.stats.smem_store_drain_stall_cycles == 1);
    smem.queue_store();
    REQUIRE_FALSE(smem.unit.current_store_path_quiescent());

    uint32_t refused = 0;
    while (!smem.unit.current_store_path_quiescent()) {
        f.step();
        REQUIRE_FALSE(f.scheduler->current_output().has_value());
        REQUIRE(f.scheduler->current_diagnostics()[0]
                == SchedulerIssueOutcome::SMEM_STORE_DRAIN);
        ++refused;
        REQUIRE(refused < 20);
        smem.tick();
    }
    // Queued (head visible), popped, 3 service cycles, one landing cycle: the
    // path was non-quiescent for exactly six scheduler evaluations, each
    // refusing the TMMA (the count trails the judgement by one step).
    REQUIRE(refused == 6);
    REQUIRE(f.stats.smem_store_drain_stall_cycles == refused + 1);
    REQUIRE(f.stats.warp_stall_unit_busy[0] == refused + 1);
    REQUIRE(smem.unit.current_completions_total() == 1);  // the in-transit term is clear too

    // The first evaluation that reads the path empty and quiescent admits the
    // TMMA (its stale refusal is counted once more at that step's SELECT);
    // the next step picks it and the one after publishes it.
    f.step();
    REQUIRE_FALSE(f.scheduler->current_output().has_value());
    REQUIRE(f.stats.smem_store_drain_stall_cycles == refused + 2);
    f.step();
    REQUIRE(f.scheduler->current_diagnostics()[0] == SchedulerIssueOutcome::ISSUED);
    REQUIRE(f.scheduler->current_act_output().has_value());
    f.step();
    REQUIRE(f.scheduler->current_output().has_value());
    REQUIRE(f.scheduler->current_output()->decoded.type == InstructionType::TMMA);
    REQUIRE(f.stats.smem_store_drain_stall_cycles == refused + 2);
}

TEST_CASE("WarpScheduler: the shared-store RAW gate's in-transit term refuses a "
          "TMMA behind this stage's own SHST even while the unit reads quiescent",
          "[scheduler][tensor][smem]") {
    // Spec §5.7: the quiescence read alone is stale-permissive across the
    // window between an SHST's issue and its arrival at the unit, so the gate
    // also requires every shared op this stage issued to have completed
    // (smem_issued_total_ against the unit's completion total). The fixture
    // has no address-generation stage, so the issued SHST never reaches the
    // unit and the path reads QUIESCENT throughout -- only the in-transit
    // term can refuse the TMMA, and it must keep refusing until a completion
    // is counted. TMEMZ reads no scratchpad and is never gated.
    SchedulerFixture f(1);
    SmemSide smem;
    f.scheduler->set_shared_mem_unit(&smem.unit);
    REQUIRE(smem.unit.current_store_path_quiescent());

    f.load_and_push(0, 0, encode_shst(/*rs2=*/5, /*rs1=*/0, 0));
    f.load_and_push(0, 4, encode_tmma_lo(5, 6, 1));

    // The SHST issues (the LDST FIFO gate sees an unwired, empty FIFO): judged,
    // picked, published. The TMMA is judged behind the pick and its first
    // refusal is counted at the SHST's face step.
    REQUIRE(step_until_issued(f, InstructionType::SHARED_STORE, 3));
    REQUIRE(f.stats.smem_store_drain_stall_cycles == 1);

    for (int k = 0; k < 4; ++k) {
        f.step();
        REQUIRE_FALSE(f.scheduler->current_output().has_value());
        REQUIRE(f.scheduler->current_diagnostics()[0]
                == SchedulerIssueOutcome::SMEM_STORE_DRAIN);
    }
    REQUIRE(f.stats.smem_store_drain_stall_cycles == 5);

    // Complete the store at the unit (queue, admit, pop, serve, land): the
    // completion total catches up with the issued total. The in-transit term
    // reads the unit's total as it stood LAST cycle (spec §4.3, the running
    // counter's registered change detector), so the first evaluation after
    // the path reads quiescent still refuses on the stale total, the next
    // admits, the TMMA is picked the step after and published the step after
    // that.
    smem.queue_store();
    while (smem.unit.current_completions_total() == 0) smem.tick();
    while (!smem.unit.current_store_path_quiescent()) smem.tick();
    REQUIRE(step_until_issued(f, InstructionType::TMMA, 4));
    REQUIRE(f.stats.smem_store_drain_stall_cycles == 7);
}

TEST_CASE("WarpScheduler: the BARRIER release waits for the scratchpad store path "
          "to be quiescent",
          "[scheduler][barrier][smem]") {
    // Spec §4.9 / §5.7 Synchronization: with every resident warp arrived, the
    // release is withheld while the SharedMemoryUnit's store path is
    // non-quiescent (a SHST queued, in service, or landing) and each such
    // cycle counts one barrier_smem_drain_hold_cycles. The release reads the
    // quiescence pin through a one-cycle sample (last cycle's value, spec
    // §4.3), so it fires on the cycle AFTER the first one the path reads
    // quiescent. A scheduler releasing on the arrival count alone releases
    // on the first all-arrived cycle and never counts.
    SchedulerFixture f(2);
    SmemSide smem;
    f.scheduler->set_shared_mem_unit(&smem.unit);
    for (uint32_t w = 0; w < 2; ++w) {
        f.load_and_push(w, 0, encode_barrier());
        f.load_and_push(w, 4, ADDI(5, 0, 7));
    }
    smem.queue_store();

    f.step();  // both BARRIERs are judged
    smem.tick();
    f.step();  // warp A arrives
    smem.tick();
    f.step();  // warp B arrives -- all arrived, but the store is in service
    smem.tick();
    REQUIRE(f.arrived_count() == 2);
    REQUIRE(f.stats.barrier_releases == 0);

    uint32_t held = 0;
    while (!smem.unit.current_store_path_quiescent()) {
        f.step();
        REQUIRE(f.stats.barrier_releases == 0);
        REQUIRE(f.arrived_count() == 2);
        REQUIRE_FALSE(f.scheduler->current_output().has_value());
        ++held;
        REQUIRE(held < 20);
        smem.tick();
    }
    REQUIRE(held > 0);
    REQUIRE(f.stats.barrier_smem_drain_hold_cycles == held);

    // Quiescent now, but the release reads last cycle's sample: one more
    // hold.
    f.step();
    REQUIRE(f.stats.barrier_releases == 0);
    REQUIRE(f.stats.barrier_smem_drain_hold_cycles == held + 1);

    // The sample reads quiescent: the release fires and a released warp is
    // picked for its ADDI this very cycle; the ADDI is on the face the step
    // after.
    f.step();
    REQUIRE(f.stats.barrier_releases == 1);
    REQUIRE(f.arrived_count() == 0);
    REQUIRE(f.scheduler->current_act_output().has_value());
    REQUIRE(f.scheduler->current_act_output()->decoded.type == InstructionType::ALU_I);
    REQUIRE(f.stats.barrier_smem_drain_hold_cycles == held + 1);
    f.step();
    REQUIRE(f.scheduler->current_output().has_value());
    REQUIRE(f.scheduler->current_output()->decoded.type == InstructionType::ALU_I);
}

TEST_CASE("WarpScheduler: a reserved SHLD's completion is classified in, before "
          "or after its slot against the scheduler's logical clock",
          "[scheduler][smem][writeback]") {
    // Spec §4.3: the SharedMemoryUnit holds nothing to the reserved slot; it
    // reads the scheduler's committed logical clock only to count the
    // completion as a hit (present cycle == deadline), early (before it --
    // the freeze-skew case) or late. The present cycle is the unit's
    // completion-evaluate clock read + 2. Three entries, one per verdict,
    // driven with the scheduler idle so its clock advances one per step.
    struct Case { int64_t deadline_offset; const char* name; };
    const std::array<Case, 3> cases = {Case{0, "hit"}, Case{+3, "early"},
                                       Case{-2, "late"}};
    for (const auto& c : cases) {
        SECTION(c.name) {
            SchedulerFixture f(1);
            SmemSide smem;
            smem.unit.set_scheduler(f.scheduler.get());
            // Advance the clock past zero so a negative offset stays meaningful.
            for (int k = 0; k < 5; ++k) f.step();

            AddrGenFIFOEntry e;
            e.valid = true;
            e.warp_id = 0;
            e.dest_reg = 5;
            e.trace.warp_id = 0;
            e.trace.is_shared_load = true;
            e.trace.active_mask = 0xFFFFFFFFu;
            e.trace.decoded.rd = 5;
            e.trace.decoded.has_rd = true;
            for (uint32_t l = 0; l < WARP_SIZE; ++l) e.trace.mem_addresses[l] = l * 4;
            // The completion evaluate is the sixth tick from now (head
            // visible, pop, 4 -> 3 -> 2 -> 1 -> 0): its clock read is the
            // committed value after five more scheduler steps.
            const uint64_t clock_at_completion =
                f.scheduler->current_logical_cycle() + 5;
            e.smem_wb_deadline = static_cast<uint64_t>(
                static_cast<int64_t>(clock_at_completion + 2) + c.deadline_offset);
            smem.fifo.stage_push(e);
            smem.fifo.commit();

            for (int k = 0; k < 6; ++k) {
                smem.tick();
                f.step();
            }
            REQUIRE(smem.unit.current_has_result());  // presented, never held
            const bool hit = c.deadline_offset == 0;
            const bool early = c.deadline_offset > 0;
            const bool late = c.deadline_offset < 0;
            REQUIRE(smem.stats.smem_wb_reserved_hits == (hit ? 1u : 0u));
            REQUIRE(smem.stats.smem_wb_reserved_early == (early ? 1u : 0u));
            REQUIRE(smem.stats.smem_wb_reserved_late == (late ? 1u : 0u));
        }
    }
}
