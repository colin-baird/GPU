#include "catch.hpp"
#include "gpu_sim/config.h"
#include "gpu_sim/decoder.h"
#include "gpu_sim/functional/functional_model.h"
#include "gpu_sim/isa.h"
#include "gpu_sim/stats.h"
#include "gpu_sim/timing/alu_unit.h"
#include "gpu_sim/timing/branch_predictor.h"
#include "gpu_sim/timing/decode_stage.h"
#include "gpu_sim/timing/divide_unit.h"
#include "gpu_sim/timing/fetch_stage.h"
#include "gpu_sim/timing/ldst_unit.h"
#include "gpu_sim/timing/memory_interface.h"
#include "gpu_sim/timing/multiply_unit.h"
#include "gpu_sim/timing/operand_collector.h"
#include "gpu_sim/timing/scoreboard.h"
#include "gpu_sim/timing/tensor_unit.h"
#include "gpu_sim/timing/sfu_unit.h"
#include "gpu_sim/timing/warp_scheduler.h"
#include "gpu_sim/timing/writeback_arbiter.h"
#include "queued_writeback_source.h"
#include "rv32_encode.h"

using namespace gpu_sim;

static IssueOutput make_issue_output(uint32_t raw, uint32_t warp_id = 0, uint32_t pc = 0) {
    IssueOutput issue;
    issue.decoded = Decoder::decode(raw);
    issue.warp_id = warp_id;
    issue.pc = pc;
    issue.trace.warp_id = warp_id;
    issue.trace.pc = pc;
    issue.trace.decoded = issue.decoded;
    issue.trace.results.fill(0);
    issue.trace.results[0] = 0x1234;
    return issue;
}

class StubExecutionUnit : public ExecutionUnit {
public:
    explicit StubExecutionUnit(ExecUnit type) : type_(type) {}

    // ExecutionUnit's pure-virtual seed_next() — the stub has no carry-forward
    // state, so the override is empty.
    void seed_next() override {}
    void evaluate() override {}
    void commit() override {}
    void reset() override { result_.valid = false; }
    bool current_busy() const override { return false; }
    bool current_has_result() const override { return result_.valid; }
    WritebackEntry consume_result() override {
        WritebackEntry entry = result_;
        result_.valid = false;
        return entry;
    }
    ExecUnit get_type() const override { return type_; }

    void set_result(uint32_t warp, uint8_t reg) {
        result_.valid = true;
        result_.warp_id = warp;
        result_.dest_reg = reg;
        result_.source_unit = type_;
    }

private:
    ExecUnit type_;
    WritebackEntry result_;
};

TEST_CASE("FetchStage: redirect flushes buffered state for a warp", "[timing]") {
    Stats stats;
    StaticDirectionalBranchPredictor predictor;
    InstructionMemory imem(64);
    imem.write(0, i_type(1, 0, isa::FUNCT3_ADD_SUB, 5, isa::OP_ALU_I));

    std::vector<WarpState> warps;
    warps.emplace_back(2);
    warps[0].reset(0);
    warps[0].instr_buffer.push(BufferEntry{});

    FetchStage fetch(1, warps.data(), imem, predictor, stats);
    // Production routes the flush through this Wire and the per-warp
    // instr_buffer.commit(flush_bit) at end-of-tick. This fixture asserts the
    // buffer is cleared after a redirect, so it wires the Wire and drives the
    // per-warp commit, mirroring TimingModel::tick().
    Wire<std::array<bool, MAX_WARPS>> flush_wire;
    fetch.set_instr_buffer_flush_request(&flush_wire);

    // Drive per-warp seed_next/commit on the warp alongside fetch.evaluate/
    // commit (the existing pattern used for Scoreboard / BranchShadowTracker).
    flush_wire.reset();
    warps[0].seed_next();
    fetch.evaluate();
    fetch.commit();
    warps[0].instr_buffer.commit(flush_wire.value()[0]);
    warps[0].commit();

    REQUIRE(fetch.current_output().has_value());
    // The redirect is COMBINATIONAL-backward out of the ALU and REGISTERED
    // once at the front end's boundary (spec §4.2): the cycle the override
    // stands, fetch only captures it — nothing is flushed, the PC is not
    // written — and the flush lands on the following cycle from the
    // registered copy. Cycle A: the transient is driven and captured.
    fetch.set_redirect_request_override(true, 0, 16);
    flush_wire.reset();
    warps[0].seed_next();
    fetch.evaluate();
    fetch.commit();
    warps[0].instr_buffer.commit(flush_wire.value()[0]);
    warps[0].commit();
    fetch.clear_redirect_request_override();
    REQUIRE(warps[0].pc_.current() == 4);   // the sequential guess, untouched
    REQUIRE_FALSE(warps[0].instr_buffer.is_empty());
    REQUIRE_FALSE(flush_wire.value()[0]);

    // Cycle B: the registered redirect applies — PC written, buffer flushed.
    // The scan does not see the transient, so the warp is still picked this
    // cycle from its stale PC (4): that word stands in the register but is
    // doomed, never live.
    flush_wire.reset();
    warps[0].seed_next();
    fetch.evaluate();
    fetch.commit();
    warps[0].instr_buffer.commit(flush_wire.value()[0]);
    warps[0].commit();

    REQUIRE(warps[0].pc_.current() == 16);
    REQUIRE(warps[0].instr_buffer.is_empty());
    REQUIRE(fetch.current_output().has_value());
    REQUIRE(fetch.current_output()->pc == 4);
    REQUIRE_FALSE(fetch.current_output_live());

    // Cycle C: the doomed word leaves the register and the first fetch from
    // the redirect target issues.
    flush_wire.reset();
    warps[0].seed_next();
    fetch.evaluate();
    fetch.commit();
    warps[0].instr_buffer.commit(flush_wire.value()[0]);
    warps[0].commit();
    REQUIRE(stats.fetch_doomed_words == 1);
    REQUIRE(fetch.current_output().has_value());
    REQUIRE(fetch.current_output()->pc == 16);
    REQUIRE(fetch.current_output_live());
}

TEST_CASE("FetchStage: backward branch prediction steers the warp PC", "[timing]") {
    Stats stats;
    StaticDirectionalBranchPredictor predictor;
    InstructionMemory imem(512);
    imem.write(64, b_type(-8, 2, 1, isa::FUNCT3_BNE, isa::OP_BRANCH));

    std::vector<WarpState> warps;
    warps.emplace_back(2);
    warps[0].reset(0x100);

    FetchStage fetch(1, warps.data(), imem, predictor, stats);
    auto tick = [&]() {
        warps[0].seed_next();
        fetch.evaluate();
        fetch.commit();
        warps[0].commit();
    };

    // Cycle 1: the branch word is fetched; the PC takes the sequential guess
    // (spec §4.2) — the word is not available in the cycle its fetch is
    // decided.
    tick();
    REQUIRE(fetch.current_output().has_value());
    REQUIRE(fetch.current_output()->prediction.predicted_taken);
    REQUIRE(fetch.current_output()->prediction.predicted_target == 0x0F8);
    REQUIRE(warps[0].pc_.current() == 0x104);

    // Cycle 2: the word stands in the register (its arrival is captured);
    // the warp is re-picked off the guess (0x104) — that word is dead.
    tick();
    REQUIRE(warps[0].pc_.current() == 0x108);
    REQUIRE(fetch.current_output()->pc == 0x104);

    // Cycle 3: the arrival rank writes the predicted target; the second
    // guess (0x108) is fetched and is dead too; the word from cycle 2 is
    // squashed here.
    tick();
    REQUIRE(warps[0].pc_.current() == 0x0F8);
    REQUIRE_FALSE(fetch.current_output_live());
    REQUIRE(stats.fetch_squashed_words == 1);

    // Cycle 4: the target is fetched and stands live from this edge; the
    // cycle-3 guess is squashed.
    tick();
    REQUIRE(fetch.current_output()->pc == 0x0F8);
    REQUIRE(fetch.current_output_live());
    REQUIRE(stats.fetch_squashed_words == 2);

    // Cycle 5: sequential streaming resumes from the target; nothing else
    // is squashed.
    tick();
    REQUIRE(fetch.current_output()->pc == 0x0FC);
    REQUIRE(fetch.current_output_live());
    REQUIRE(stats.fetch_squashed_words == 2);
}

TEST_CASE("DecodeStage: EBREAK enrolls into the buffer like any instruction",
          "[timing]") {
    // New fault-registration contract (spec §4.8, contract §1): decode has NO
    // fault role. EBREAK is decoded and pushed into the instruction buffer like
    // any other instruction; the fault registers only when the scheduler issues
    // it, behind the branch-shadow gate. This test verifies the enrollment.
    Stats stats;
    StaticDirectionalBranchPredictor predictor;
    InstructionMemory imem(64);
    imem.write(0, i_type(1, 0, 0, 0, isa::OP_SYSTEM));

    std::vector<WarpState> warps;
    warps.emplace_back(2);
    warps[0].reset(0);

    FetchStage fetch(1, warps.data(), imem, predictor, stats);
    // Drive per-warp seed_next/commit alongside fetch.evaluate/commit so the
    // pc_ / active_ Reg lifecycle matches every other fixture in this file.
    warps[0].seed_next();
    fetch.evaluate();
    fetch.commit();
    warps[0].commit();

    DecodeStage decode(warps.data(), fetch);
    // Decode is one registered rank (spec §4.2): the first cycle loads the
    // word into the rank, the second pushes it. decode.evaluate() stages
    // the push via instr_buffer.stage_push(); the per-warp commit (driven
    // from TimingModel::tick() in production) applies it. Drive it directly
    // here.
    decode.seed_next();
    decode.evaluate();
    decode.commit();
    warps[0].instr_buffer.commit();
    REQUIRE(warps[0].instr_buffer.is_empty());
    REQUIRE(decode.current_rank_warp() == std::optional<uint32_t>(0));
    decode.seed_next();
    decode.evaluate();
    decode.commit();
    warps[0].instr_buffer.commit();

    // The EBREAK is now a normal buffer entry — no side-channel, no special
    // "not enqueued" behavior.
    REQUIRE_FALSE(warps[0].instr_buffer.is_empty());
    REQUIRE(warps[0].instr_buffer.front().decoded.type ==
            InstructionType::EBREAK);
    REQUIRE(warps[0].instr_buffer.front().pc == 0);
}

TEST_CASE("DecodeStage: redirect drops carried-forward pending decode", "[timing]") {
    Stats stats;
    StaticDirectionalBranchPredictor predictor;
    InstructionMemory imem(64);
    imem.write(0, i_type(7, 0, isa::FUNCT3_ADD_SUB, 5, isa::OP_ALU_I));

    std::vector<WarpState> warps;
    warps.emplace_back(2);  // buffer depth 2
    warps[0].reset(0);

    FetchStage fetch(1, warps.data(), imem, predictor, stats);
    // Drive per-warp seed_next/commit.
    warps[0].seed_next();
    fetch.evaluate();
    fetch.commit();
    warps[0].commit();
    REQUIRE(fetch.current_output().has_value());

    DecodeStage decode(warps.data(), fetch);
    // The buffer-full check lives in decode.evaluate() (not decode.commit()).
    // Fill the buffer BEFORE the rank's push cycle so the push is refused
    // and the entry moves into the pending slot — the exact state a
    // mispredict redirect must invalidate. The first decode cycle only loads
    // the rank (spec §4.2); the second is the refused push.
    warps[0].instr_buffer.push(BufferEntry{});
    warps[0].instr_buffer.push(BufferEntry{});
    decode.seed_next();
    decode.evaluate();
    decode.commit();
    REQUIRE(decode.current_rank_warp().has_value());
    REQUIRE_FALSE(decode.current_pending_warp().has_value());
    decode.seed_next();
    decode.evaluate();
    decode.commit();
    REQUIRE(decode.current_pending_warp().has_value());  // refused, pending
    REQUIRE(warps[0].instr_buffer.size() == 2);

    // Clear the fetch output so the invalidating decode.evaluate() does not
    // re-stage a fresh entry — in the real pipeline fetch.evaluate() clears
    // its own output for the redirected warp earlier in the same tick.
    // active_ is Reg<bool>; initialize sets both committed and staged slots —
    // the post-fetch eligibility scan must observe the warp as inactive
    // immediately.
    warps[0].active_.initialize(false);
    warps[0].seed_next();
    fetch.evaluate();
    fetch.commit();
    warps[0].commit();
    REQUIRE_FALSE(fetch.current_output().has_value());

    // The redirect-invalidate runs at the top of evaluate(), reading the
    // redirect the front end registered last cycle (fetch's
    // current_redirect(), here driven by the test override, which stands in
    // for the registered copy and so applies THIS cycle). It drops the
    // pending entry for the redirected warp before commit() would push it.
    decode.set_redirect_request_override(true, 0);
    decode.seed_next();
    decode.evaluate();
    decode.commit();
    decode.clear_redirect_request_override();

    // The shadow pending entry was dropped — no third push into the buffer.
    REQUIRE_FALSE(decode.current_pending_warp().has_value());
    REQUIRE(warps[0].instr_buffer.size() == 2);
}

TEST_CASE("Fetch skips warp with full buffer", "[timing]") {
    Stats stats;
    StaticDirectionalBranchPredictor predictor;
    InstructionMemory imem(64);
    imem.write(0, i_type(7, 0, isa::FUNCT3_ADD_SUB, 5, isa::OP_ALU_I));
    imem.write(1, i_type(9, 0, isa::FUNCT3_ADD_SUB, 6, isa::OP_ALU_I));

    std::vector<WarpState> warps;
    warps.emplace_back(1);  // buffer depth 1
    warps[0].reset(0);

    FetchStage fetch(1, warps.data(), imem, predictor, stats);

    // First fetch succeeds
    fetch.evaluate();
    fetch.commit();
    REQUIRE(fetch.current_output().has_value());

    // Simulate decode consuming the output by leaving decode "ready" (the
    // FetchStage default when no DecodeStage is wired). The
    // decode.ready_to_consume_fetch() READY/STALL signal replaces an explicit
    // consume_output() handshake.
    fetch.set_decode_ready_override(true);

    // Fill the buffer so the warp becomes ineligible for fetch
    warps[0].instr_buffer.push(BufferEntry{});
    REQUIRE(warps[0].instr_buffer.is_full());

    // Fetch evaluates but skips the warp (buffer full) — no output produced
    fetch.evaluate();
    fetch.commit();
    REQUIRE_FALSE(fetch.current_output().has_value());

    // Free a buffer slot — fetch should succeed again
    warps[0].instr_buffer.pop();
    fetch.evaluate();
    fetch.commit();
    REQUIRE(fetch.current_output().has_value());
}

TEST_CASE("Fetch stalls when decode has unconsumed output", "[timing]") {
    Stats stats;
    StaticDirectionalBranchPredictor predictor;
    InstructionMemory imem(64);
    imem.write(0, i_type(7, 0, isa::FUNCT3_ADD_SUB, 5, isa::OP_ALU_I));
    imem.write(1, i_type(9, 0, isa::FUNCT3_ADD_SUB, 6, isa::OP_ALU_I));

    std::vector<WarpState> warps;
    warps.emplace_back(2);  // buffer depth 2
    warps[0].reset(0);

    FetchStage fetch(1, warps.data(), imem, predictor, stats);

    // First fetch succeeds — PC advances to 4
    warps[0].seed_next();
    fetch.evaluate();
    fetch.commit();
    warps[0].commit();
    REQUIRE(fetch.current_output().has_value());
    uint32_t pc_after_first = warps[0].pc_.current();
    REQUIRE(pc_after_first == 4);

    // Simulate decode being blocked via the READY/STALL signal. Second fetch
    // should stall (backpressure) — PC must not advance.
    fetch.set_decode_ready_override(false);
    warps[0].seed_next();
    fetch.evaluate();
    fetch.commit();
    warps[0].commit();
    REQUIRE(fetch.current_output().has_value());  // retains first output
    REQUIRE(warps[0].pc_.current() == pc_after_first);  // PC unchanged

    // Decode becomes ready — next fetch should proceed.
    fetch.set_decode_ready_override(true);
    warps[0].seed_next();
    fetch.evaluate();
    fetch.commit();
    warps[0].commit();
    REQUIRE(fetch.current_output().has_value());
    REQUIRE(warps[0].pc_.current() == 8);  // PC advanced to next instruction
}

TEST_CASE("BranchPredictor: backward branches taken, forward branches not taken", "[timing]") {
    StaticDirectionalBranchPredictor predictor;

    const uint32_t forward_branch = b_type(8, 2, 1, isa::FUNCT3_BNE, isa::OP_BRANCH);
    const auto forward_prediction = predictor.predict(0x100, forward_branch);
    REQUIRE(forward_prediction.is_control_flow);
    REQUIRE_FALSE(forward_prediction.predicted_taken);
    REQUIRE(forward_prediction.predicted_target == 0x108);

    const uint32_t backward_branch = b_type(-8, 2, 1, isa::FUNCT3_BNE, isa::OP_BRANCH);
    const auto backward_prediction = predictor.predict(0x100, backward_branch);
    REQUIRE(backward_prediction.is_control_flow);
    REQUIRE(backward_prediction.predicted_taken);
    REQUIRE(backward_prediction.predicted_target == 0x0F8);

    const uint32_t jal = j_type(8, 5, isa::OP_JAL);
    const auto jal_prediction = predictor.predict(0x100, jal);
    REQUIRE(jal_prediction.is_control_flow);
    REQUIRE(jal_prediction.predicted_taken);
    REQUIRE(jal_prediction.predicted_target == 0x108);

    const uint32_t jalr = i_type(0, 1, 0, 5, isa::OP_JALR);
    const auto jalr_prediction = predictor.predict(0x100, jalr);
    REQUIRE(jalr_prediction.is_control_flow);
    REQUIRE_FALSE(jalr_prediction.predicted_taken);
}

TEST_CASE("OperandCollector: TMMA gathers in one cycle like a standard op",
          "[timing][operand_collector]") {
    // Timing claim T1 (spec §2.2/§4.4): TMMA reads its weight base through the
    // rd-field mux on the existing two-source gather path (rs1 + the rd field
    // reinterpreted as source #2) -- no third GPRF port, no second gather
    // cycle. This test fails if the operand collector serialized TMMA into
    // two cycles (output absent after the first evaluate()).
    Stats stats;
    OperandCollector opcoll(stats);

    // Baseline: an ADDI completes its gather in one evaluate().
    auto addi_issue = make_issue_output(i_type(1, 0, isa::FUNCT3_ADD_SUB, 5, isa::OP_ALU_I));
    opcoll.accept(addi_issue);
    // current_busy() reads committed state. Latch via commit() before observing
    // the post-accept busy bit.
    opcoll.commit();
    REQUIRE(opcoll.current_busy());
    opcoll.evaluate();
    // The opcoll->unit output is REGISTERED — current_output() exposes the
    // committed slot, observed after commit().
    opcoll.commit();
    REQUIRE(opcoll.current_output().has_value());
    REQUIRE_FALSE(opcoll.current_busy());

    opcoll.reset();

    // TMMA must behave identically: output present and slot free after the
    // SINGLE first evaluate()/commit(). If the gather needed a second cycle,
    // the output would be absent and current_busy() still asserted here.
    auto tmma_issue = make_issue_output(
        i_type(/*imm=tmem_row*/ 3, /*rs1=a_base*/ 1, isa::FUNCT3_TMMA_LO,
               /*rd_field=b_base*/ 2, isa::OP_TENSOR));
    opcoll.accept(tmma_issue);
    opcoll.commit();
    REQUIRE(opcoll.current_busy());
    opcoll.evaluate();
    opcoll.commit();
    REQUIRE(opcoll.current_output().has_value());   // produced after ONE cycle
    REQUIRE_FALSE(opcoll.current_busy());            // slot free after ONE cycle
    // The handed-off op is still a TMMA (off-arbiter, target TENSOR unit).
    REQUIRE(opcoll.current_output()->decoded.type == InstructionType::TMMA);
    REQUIRE(opcoll.current_output()->decoded.target_unit == ExecUnit::TENSOR);
}

TEST_CASE("ALUUnit: accepted work traverses the 4-stage pipe to writeback",
          "[timing]") {
    // The ALU is a 4-stage pipeline (EX0/EX1/EX2/EX3, spec sec 4.6): an
    // accepted op occupies EX0 after its accept tick, EX1 the next, EX2 the
    // next, and produces its result at the end of its EX3 tick. accept()
    // presents the dispatch face for ONE tick; evaluate() captures it into
    // the EX0 slot.
    Stats stats;
    ALUUnit alu(stats);
    auto issue = make_issue_output(i_type(1, 0, isa::FUNCT3_ADD_SUB, 5, isa::OP_ALU_I));

    alu.accept(DispatchInput{issue.decoded, issue.trace, issue.warp_id, issue.pc}, 12);
    alu.evaluate();
    alu.commit();
    REQUIRE(alu.current_busy());                 // EX0 occupied
    REQUIRE_FALSE(alu.current_has_result());

    alu.evaluate();
    alu.commit();
    REQUIRE(alu.current_busy());                 // EX1 occupied
    REQUIRE_FALSE(alu.current_has_result());

    alu.evaluate();
    alu.commit();
    REQUIRE(alu.current_busy());                 // EX2 occupied
    REQUIRE_FALSE(alu.current_has_result());

    // The unit->arbiter edge is REGISTERED: EX3's evaluate() writes
    // next_result_buffer_; current_has_result()/consume_result() read the
    // committed slot, so commit() latches the result.
    alu.evaluate();
    alu.commit();
    REQUIRE(alu.current_has_result());

    // consume_result() is a pure read. The result clears naturally — the next
    // evaluate() assigns next_result_buffer_ fresh and commit() flips it.
    auto wb = alu.consume_result();
    REQUIRE(wb.valid);
    REQUIRE(wb.dest_reg == 5);
    REQUIRE(wb.issue_cycle == 12);
    alu.evaluate();
    alu.commit();
    // The result rank is empty, but the SKID rank behind it captured exactly
    // what that overwrite discarded (spec sec 4.7), so the unit's drain
    // occupancy — what the panic-drain query reads — stays high for this one
    // extra edge. It is NOT presented: no arbiter is wired here, so the
    // selected face is the result rank, and in the machine a consumed result
    // rank implies the following cycle cannot be frozen.
    REQUIRE(alu.current_busy());
    REQUIRE_FALSE(alu.current_has_result());

    // One more unfrozen edge copies the (now empty) result rank over the skid,
    // so the stale copy is gone and the unit is fully drained.
    alu.evaluate();
    alu.commit();
    REQUIRE_FALSE(alu.current_busy());
    REQUIRE_FALSE(alu.current_has_result());
}

TEST_CASE("MultiplyUnit: consecutive results drain through the pipeline register", "[timing]") {
    // The result buffer is a plain double-buffered pipeline register and
    // consume_result() is a pure read — there is no head-blocked hold.
    // evaluate() pops a ready head unconditionally; a consumed result
    // self-clears when the next non-stalled commit() flips a fresh
    // next_result_buffer_. (In the full machine the scheduler's writeback
    // bitmap guarantees the prior result was consumed before a fresh one is
    // produced.) This test feeds a 1-stage MUL one op per cycle and verifies
    // each result appears, is consumed, and clears. Warp-wide lanes (32) pin
    // a zero lane-drain tail — the drain tail has its own test below.
    Stats stats;
    MultiplyUnit mul(1, stats, /*num_lanes=*/32);
    auto first = make_issue_output(r_type(isa::FUNCT7_MULDIV, 2, 1, isa::FUNCT3_MUL, 5,
                                          isa::OP_ALU_R));
    auto second = make_issue_output(r_type(isa::FUNCT7_MULDIV, 2, 1, isa::FUNCT3_MUL, 6,
                                           isa::OP_ALU_R));

    // Cycle 0: accept first (1-stage -> cycles_remaining 1, evaluate decrements
    // to 0 and pops into next_result_buffer_), commit latches it.
    mul.accept(DispatchInput{first.decoded, first.trace, first.warp_id, first.pc}, 1);
    mul.evaluate();
    mul.commit();
    REQUIRE(mul.current_has_result());
    auto first_wb = mul.consume_result();   // pure read
    REQUIRE(first_wb.dest_reg == 5);

    // Cycle 1: accept second; evaluate() overwrites next_result_buffer_ fresh
    // with the second result; commit() flips it (clearing the consumed first).
    mul.accept(DispatchInput{second.decoded, second.trace, second.warp_id, second.pc}, 2);
    mul.evaluate();
    mul.commit();
    REQUIRE(mul.current_has_result());
    auto second_wb = mul.consume_result();
    REQUIRE(second_wb.dest_reg == 6);

    // Cycle 2: idle evaluate() assigns next_result_buffer_ {valid:false};
    // commit() clears the result buffer. The SKID rank behind it (spec sec 4.7)
    // now holds the copy of the second result that this overwrite discarded, so
    // the drain occupancy is still high for this one edge — but nothing is
    // presented (no arbiter wired -> the selected face is the result rank).
    mul.evaluate();
    mul.commit();
    REQUIRE_FALSE(mul.current_has_result());
    REQUIRE(mul.current_busy());

    // Cycle 3: the next unfrozen edge copies the empty result rank over the
    // skid; the pipeline is fully drained.
    mul.evaluate();
    mul.commit();
    REQUIRE_FALSE(mul.current_has_result());
    REQUIRE_FALSE(mul.current_busy());
}

TEST_CASE("MultiplyUnit: 3-stage pipelined throughput (II=1)",
          "[timing]") {
    // Spec §4.5: multiply is "pipelined; accepts new op every cycle" with
    // parameterizable STAGES (default 3). A unit that accepted every cycle but
    // was not actually pipelined would serialize — the second op's result would
    // appear at cycle 2*STAGES instead of STAGES+1. This binds both the II=1
    // acceptance and the multi-stage fill/drain shape.
    // Warp-wide lanes (32): zero lane-drain tail, isolating the II=1 /
    // stage-depth shape. The narrow-lane drain tail has its own test below.
    Stats stats;
    MultiplyUnit mul(3, stats, /*num_lanes=*/32);
    auto op0 = make_issue_output(r_type(isa::FUNCT7_MULDIV, 2, 1, isa::FUNCT3_MUL, 5,
                                        isa::OP_ALU_R));
    auto op1 = make_issue_output(r_type(isa::FUNCT7_MULDIV, 2, 1, isa::FUNCT3_MUL, 6,
                                        isa::OP_ALU_R));
    auto op2 = make_issue_output(r_type(isa::FUNCT7_MULDIV, 2, 1, isa::FUNCT3_MUL, 7,
                                        isa::OP_ALU_R));

    // Accept 3 ops back-to-back — the fully-pipelined MUL accepts one op per
    // cycle by construction (accept() is unconditional; the scheduler's
    // writeback bitmap is the only throughput limiter). current_busy() reports
    // "work in flight" (pipeline non-empty or a result buffered) — the
    // panic-drain query — so it is true once the pipeline is occupied; it
    // does not gate accept().
    REQUIRE_FALSE(mul.current_busy());
    mul.accept(DispatchInput{op0.decoded, op0.trace, op0.warp_id, op0.pc}, 0);
    mul.evaluate();  // advance cycle 0→1
    mul.commit();
    mul.accept(DispatchInput{op1.decoded, op1.trace, op1.warp_id, op1.pc}, 1);
    mul.evaluate();  // advance cycle 1→2
    mul.commit();
    mul.accept(DispatchInput{op2.decoded, op2.trace, op2.warp_id, op2.pc}, 2);

    // No result yet — op0 was accepted at cycle 0 with 3 cycles remaining, so
    // after 2 evaluates it still has 1 cycle to go.
    REQUIRE_FALSE(mul.current_has_result());
    mul.evaluate();  // cycle 2→3: op0 drains
    mul.commit();
    REQUIRE(mul.current_has_result());
    auto wb0 = mul.consume_result();
    REQUIRE(wb0.dest_reg == 5);

    // op1 drains on the very next cycle (II=1 means staggered output).
    mul.evaluate();
    mul.commit();
    REQUIRE(mul.current_has_result());
    auto wb1 = mul.consume_result();
    REQUIRE(wb1.dest_reg == 6);

    // op2 drains one cycle after that.
    mul.evaluate();
    mul.commit();
    REQUIRE(mul.current_has_result());
    auto wb2 = mul.consume_result();
    REQUIRE(wb2.dest_reg == 7);

    REQUIRE(stats.mul_stats.instructions == 3);
}

TEST_CASE("MultiplyUnit: narrow lane front end adds the (groups-1) drain tail",
          "[timing]") {
    // Spec §4.4: the multiply unit is num_multiply_lanes wide; a warp drains
    // through its front end in ceil(WARP_SIZE/lanes) groups, and the last
    // group enters the pipeline (groups - 1) cycles after accept. The unit's
    // occupancy is therefore stages + (groups - 1): with the default 4 lanes
    // (8 groups) and a 3-stage pipeline the result pops 7 cycles after a
    // warp-wide unit's would.
    constexpr uint32_t kStages = 3;
    constexpr uint32_t kLanes = 4;
    const uint32_t groups = compute_multiply_drain_groups(kLanes);
    REQUIRE(groups == 8);

    Stats stats;
    MultiplyUnit mul(kStages, stats, kLanes);
    auto op = make_issue_output(r_type(isa::FUNCT7_MULDIV, 2, 1, isa::FUNCT3_MUL, 5,
                                       isa::OP_ALU_R));
    mul.accept(DispatchInput{op.decoded, op.trace, op.warp_id, op.pc}, 0);

    // The warp-wide equivalent would pop after kStages evaluates; the narrow
    // unit holds the op for the (groups - 1)-cycle drain tail on top.
    for (uint32_t c = 0; c < kStages + groups - 2; ++c) {
        mul.evaluate();
        mul.commit();
        REQUIRE_FALSE(mul.current_has_result());
        REQUIRE(mul.current_busy());
    }
    mul.evaluate();
    mul.commit();
    REQUIRE(mul.current_has_result());
    REQUIRE(mul.consume_result().dest_reg == 5);
}

TEST_CASE("DivideUnit: result appears after data-dependent latency", "[timing]") {
    Stats stats;
    DivideUnit div(stats);
    auto issue = make_issue_output(r_type(isa::FUNCT7_MULDIV, 2, 1, isa::FUNCT3_DIV, 5,
                                          isa::OP_ALU_R));
    // Divisor-independent formula (spec §4.6): iters = msb(|dividend|)+1 per
    // lane, and each of the 8 lane-groups charges INIT + iterations + FIXUP.
    // Pin the worst case (signed DIV of 0x80000000 -> |.| msb 31 -> 32 per
    // group -> K = kDivideWorstCompute = 272) so the full window below is
    // exercised; the zero default would be a K = 24 op.
    issue.trace.div_dividend.fill(0x80000000u);

    div.accept(DispatchInput{issue.decoded, issue.trace, issue.warp_id, issue.pc}, 3);
    // The face and SELECT cycles plus the K = 272 group-schedule cycles, then
    // the finished rank traverses the single-cycle PUSH completion stage
    // (spec §4.6): the result surfaces after K + 3 = 275 evaluate/commit
    // pairs, so it is absent across the first 274.
    for (uint32_t i = 0; i < kDivideWorstCompute + 2; ++i) {
        REQUIRE_FALSE(div.current_has_result());
        div.evaluate();
        div.commit();
    }
    REQUIRE_FALSE(div.current_has_result());
    // The unit->arbiter edge is REGISTERED — the (K+3)th evaluate drains the
    // PUSH stage, staging the completion-slot load; commit() latches it so
    // current_has_result() (slot occupied) reads it the next cycle.
    div.evaluate();
    div.commit();
    REQUIRE(div.current_has_result());
}

TEST_CASE("DivideUnit: busy from accept until the buffered result drains",
          "[timing]") {
    // Spec §4.6: divide is "iterative (radix-2) with early-out; busy until
    // its result drains". current_busy() is FULL occupancy — it must stay
    // true for every cycle of the compute window (the face cycle plus the
    // per-group INIT/iteration/FIXUP schedule), through the PUSH completion
    // stage, AND while the result sits in the completion slot awaiting its
    // writeback drain. The compute Reg (busy()) covers only the compute
    // window; the gap between the two accessors is the no-overlap contract.
    Stats stats;
    DivideUnit div(stats);
    auto issue = make_issue_output(r_type(isa::FUNCT7_MULDIV, 2, 1, isa::FUNCT3_DIV, 5,
                                          isa::OP_ALU_R));
    // Divisor-independent formula (spec §4.6): pin the worst case so the busy
    // flag is asserted across the full K + 2 = 274 compute window. Signed DIV
    // of dividend 0x80000000 -> |.| msb 31 -> 32 iterations per group ->
    // K = kDivideWorstCompute = 272. (The zero default is a K = 24 op.)
    issue.trace.div_dividend.fill(0x80000000u);

    REQUIRE_FALSE(div.current_busy());
    div.accept(DispatchInput{issue.decoded, issue.trace, issue.warp_id, issue.pc}, 0);
    // current_busy() reads committed state; latch the post-accept state.
    div.commit();

    for (uint32_t i = 0; i < kDivideWorstCompute + 1; ++i) {
        REQUIRE(div.current_busy());
        REQUIRE(div.busy());  // still inside the compute window
        div.evaluate();
        div.commit();
    }
    // The (K+2)th evaluate finishes compute and hands the result to the PUSH
    // completion stage; commit() latches the freed compute slot.
    REQUIRE(div.current_busy());
    div.evaluate();
    div.commit();

    // Compute completed — the compute Reg has drained, but the unit REMAINS
    // busy: the result is in the PUSH stage, and a second accept would
    // clobber the single completion slot it is about to load.
    REQUIRE_FALSE(div.busy());
    REQUIRE(div.current_busy());
    REQUIRE_FALSE(div.current_has_result());

    // The PUSH cycle: its commit() latches the completion-slot load. Busy
    // stays asserted — the buffered result holds the unit.
    div.evaluate();
    div.commit();
    REQUIRE(div.current_has_result());
    REQUIRE(div.current_busy());
    REQUIRE_FALSE(div.busy());

    // consume_result() is a pure read that stages the slot clear via the
    // backward drain wire; commit() applies the clear. So an
    // evaluate()+commit() pair drains the slot — and ONLY then does the unit
    // free for the next divide.
    div.consume_result();
    div.evaluate();
    div.commit();
    REQUIRE_FALSE(div.current_busy());
    REQUIRE_FALSE(div.current_has_result());
}

TEST_CASE("TensorUnit: accept pushes into the FIFO; current_busy reflects occupancy",
          "[timing][tensor]") {
    Stats stats;
    TensorUnit tensor(/*array_dim=*/16, /*fifo_depth=*/4, stats,
                      /*num_banks=*/32);

    DispatchInput input;
    input.decoded.type = InstructionType::TMMA;
    input.warp_id = 2;

    REQUIRE_FALSE(tensor.current_busy());
    REQUIRE(tensor.current_fifo_size() == 0);

    tensor.accept(input, 0);
    // accept() writes only the staged slot; commit() latches it (mirroring
    // DivideUnit::accept()'s own test pattern above).
    tensor.commit();

    REQUIRE(tensor.current_busy());
    REQUIRE(tensor.current_fifo_size() == 1);
    REQUIRE(tensor.current_fifo_pushes() == 1);
    // TENSOR never presents at the writeback arbiter (spec §4.6.1, §4.7).
    REQUIRE_FALSE(tensor.current_has_result());
}

TEST_CASE("TensorUnit: TMMA completion decrements the outstanding-tensor counter "
          "at the pinned cycle",
          "[timing][tensor]") {
    // Spec §4.6.1's pinned timing constants (array_dim=16,
    // array_input_stage_depth=1, mac_pipeline_depth=3, sum_pipeline_depth=2,
    // tmem_rmw_pipeline_depth=3): a TMMA's last output row EXITS the array at
    // S + array_dim + (input_stage + mac_pipe + sum_pipe), and because TMMA
    // is `+=` that row is then read-modify-written into TMEM -- its
    // accumulated value is PRESENTED at the write port
    // tmem_rmw_pipeline_depth cycles later. Completion fires the cycle the
    // op's final TMEM write is presented, so the offset is
    // array_dim + (input_stage + mac_pipe + sum_pipe) + rmw_pipe = 25.
    // From a cold start the streamer must first acquire SMEM ownership
    // (§5.7) -- a one-cycle REGISTERED handoff (request this cycle, committed
    // next) -- and then FILL the operand staging buffer before the tile may
    // start (§4.6.1's start gate). With accept() landing before any
    // evaluate() (logical cycle 0), ownership is requested on logical
    // cycle 1 and committed for cycle 2; the fill is DECIDED on cycle 2 and
    // its four 128-B bank-row reads run on cycles 3..6 (a 256-B tile is two
    // such reads, and A and B are fetched on SEPARATE cycles -- a cold start
    // has no resident A tile to reuse); operands are resident at cycle 7, so
    // S = 7 and completion = 7 + 25 = 32 -- i.e. the 32nd evaluate()/commit()
    // pair after accept().
    Stats stats;
    Scoreboard scoreboard;
    TensorUnit tensor(/*array_dim=*/16, /*fifo_depth=*/4, stats,
                      /*num_banks=*/32);
    tensor.set_scoreboard(&scoreboard);

    constexpr WarpId kWarp = 2;
    scoreboard.seed_next();
    scoreboard.increment_outstanding_tensor(kWarp);
    scoreboard.commit();
    REQUIRE(scoreboard.current_outstanding_tensor(kWarp) == 1);

    DispatchInput input;
    input.decoded.type = InstructionType::TMMA;
    input.warp_id = kWarp;
    tensor.accept(input, 0);
    tensor.commit();

    for (uint32_t cycle = 1; cycle <= 31; ++cycle) {
        scoreboard.seed_next();
        tensor.evaluate();
        tensor.commit();
        // TensorUnit::commit() stages the decrement into the scoreboard's
        // next_ slot (a plain Reg -- no committed twin surfaces until this
        // commit() runs), mirroring TimingModel's own per-tick
        // scoreboard_.commit() call.
        scoreboard.commit();
        REQUIRE(tensor.current_busy());
        REQUIRE(scoreboard.current_outstanding_tensor(kWarp) == 1);
    }

    // The 32nd evaluate()/commit() observes the completion and stages the
    // backward counter-decrement wire; commit() applies it.
    scoreboard.seed_next();
    tensor.evaluate();
    tensor.commit();
    scoreboard.commit();

    REQUIRE_FALSE(tensor.current_busy());
    REQUIRE(scoreboard.current_outstanding_tensor(kWarp) == 0);
    REQUIRE(stats.tensor_mma_count == 1);
}

// Binds the sweepable rigid feed-forward terms of §4.6.1's TMMA completion
// offset -- the multiplier-pipeline and adder-tree terms of the in-array
// latency L = array_input_stage_depth + mac_pipeline_depth +
// sum_pipeline_depth, and the tmem_rmw_pipeline_depth term of the TMEM
// accumulate read-modify-write behind the array -- and their two shared
// structural properties:
//   * each is a RIGID feed-forward shift -- depth P moves completion by exactly
//     P, never by P*array_dim (no term is per-row or per-tap);
//   * none touches the tile cadence -- back-to-back TMMAs still complete
//     array_dim apart at any depth, because the cadence is the activation
//     stream's array_dim rows and the weight commit holds no state across it.
// A model that folded a depth into a per-row term, or that let latency leak
// into the steady-state spacing, fails one of these.
TEST_CASE("TensorUnit: mac, sum and tmem_rmw pipeline depths shift TMMA "
          "completion rigidly and leave the tile cadence untouched",
          "[timing][tensor]") {
    // Same cold-start chain as the pinned-cycle test above: S = 7.
    constexpr uint64_t kStart = 7;
    constexpr uint32_t kDim = 16;
    // The array's activation input stage, at its default: a further rigid
    // feed-forward term, additive on completion exactly like the ones swept
    // below.
    constexpr uint32_t kInStage = 1;

    auto first_two_completions = [](uint32_t mac_depth, uint32_t rmw_depth = 3,
                                    uint32_t sum_depth = 2) {
        Stats stats;
        TensorUnit tensor(kDim, /*fifo_depth=*/4, stats, /*num_banks=*/32,
                          /*stage_pair_slots=*/2, mac_depth, rmw_depth,
                          /*array_input_stage_depth=*/kInStage,
                          /*stage_readout_depth=*/3, sum_depth);
        DispatchInput input;
        input.decoded.type = InstructionType::TMMA;
        input.warp_id = 0;
        tensor.accept(input, 0);
        tensor.commit();
        // A second TMMA, whose own 4-fetch fill is hidden behind the first
        // tile's stream, so the start gate cannot mask the cadence.
        tensor.accept(input, 0);
        tensor.commit();

        std::vector<uint64_t> completions;
        uint64_t seen = 0;
        for (uint64_t cycle = 1; cycle <= 400 && completions.size() < 2; ++cycle) {
            tensor.evaluate();
            tensor.commit();
            if (stats.tensor_mma_count > seen) {
                seen = stats.tensor_mma_count;
                completions.push_back(cycle);
            }
        }
        return completions;
    };

    // ---- First arm: the multiplier pipeline depth -------------------------
    // Depth 0: S + array_dim, plus the input stage, the default 2-stage adder
    // tree and the default 3-stage TMEM accumulate RMW behind the array.
    const auto d0 = first_two_completions(0);
    REQUIRE(d0.size() == 2);
    CHECK(d0[0] == kStart + kDim + kInStage + 2 + 3);  // 29

    // The shipped depth: exactly +3, not +3*array_dim.
    const auto d3 = first_two_completions(3);
    REQUIRE(d3.size() == 2);
    CHECK(d3[0] == kStart + kDim + kInStage + 3 + 2 + 3);  // 32
    CHECK(d3[0] - d0[0] == 3);

    // A deliberately large depth stays linear -- rigid, not compounding.
    const auto d9 = first_two_completions(9);
    REQUIRE(d9.size() == 2);
    CHECK(d9[0] - d0[0] == 9);

    // Cadence invariance: the second tile lands array_dim after the first at
    // every depth.
    CHECK(d0[1] - d0[0] == kDim);
    CHECK(d3[1] - d3[0] == kDim);
    CHECK(d9[1] - d9[0] == kDim);

    // ---- Second arm: the TMEM accumulate RMW depth -----------------------
    // The RMW pipe sits BEHIND the array (read addr -> registered RAM q ->
    // registered adder sum -> write presented), so it has exactly the same two
    // structural properties as the multiplier pipe: a rigid feed-forward shift
    // on completion, and no effect at all on the tile cadence. Fixed mac
    // depth, varying rmw depth.
    constexpr uint32_t kMacDepth = 3;
    const auto r0 = first_two_completions(kMacDepth, /*rmw_depth=*/0);
    REQUIRE(r0.size() == 2);
    CHECK(r0[0] == kStart + kDim + kInStage + kMacDepth + 2);  // 29

    const auto r3 = first_two_completions(kMacDepth, /*rmw_depth=*/3);
    REQUIRE(r3.size() == 2);
    CHECK(r3[0] == kStart + kDim + kInStage + kMacDepth + 2 + 3);  // 32
    CHECK(r3[0] - r0[0] == 3);

    const auto r9 = first_two_completions(kMacDepth, /*rmw_depth=*/9);
    REQUIRE(r9.size() == 2);
    CHECK(r9[0] - r0[0] == 9);

    CHECK(r0[1] - r0[0] == kDim);
    CHECK(r3[1] - r3[0] == kDim);
    CHECK(r9[1] - r9[0] == kDim);

    // ---- Third arm: the adder-tree depth ----------------------------------
    // The dot-product units' adder tree sits between the multipliers and the
    // array's output-row register: the same rigid, cadence-free shift. Fixed
    // mac and rmw depths, varying sum depth.
    constexpr uint32_t kRmwDepth = 3;
    const auto s0 = first_two_completions(kMacDepth, kRmwDepth, /*sum_depth=*/0);
    REQUIRE(s0.size() == 2);
    CHECK(s0[0] == kStart + kDim + kInStage + kMacDepth + kRmwDepth);  // 30

    const auto s2 = first_two_completions(kMacDepth, kRmwDepth, /*sum_depth=*/2);
    REQUIRE(s2.size() == 2);
    CHECK(s2[0] == kStart + kDim + kInStage + kMacDepth + 2 + kRmwDepth);  // 32
    CHECK(s2[0] - s0[0] == 2);

    const auto s9 = first_two_completions(kMacDepth, kRmwDepth, /*sum_depth=*/9);
    REQUIRE(s9.size() == 2);
    CHECK(s9[0] - s0[0] == 9);

    CHECK(s0[1] - s0[0] == kDim);
    CHECK(s2[1] - s2[0] == kDim);
    CHECK(s9[1] - s9[0] == kDim);
}

// Binds claim #1 (SFU occupancy = ceil(32/2) drain groups + SFU_PIPE_DEPTH = 24
// cycles at the default 2 lanes, spec §2.3.4 / §4.5).
// Negative-space assertion across cycles 0..23, positive assertion at cycle 24.
// A stub that completed in 0 cycles -- or any off-by-one -- would trip one of
// the interior REQUIRE_FALSE calls or the final REQUIRE.
TEST_CASE("SfuUnit: result latency is exactly 24 cycles", "[timing][sfu]") {
    Stats stats;
    SfuUnit tlookup(stats);
    auto issue = make_issue_output(i_type(16, 1, 0, 5, isa::OP_TLOOKUP));

    REQUIRE_FALSE(tlookup.busy());
    REQUIRE_FALSE(tlookup.current_has_result());

    tlookup.accept(DispatchInput{issue.decoded, issue.trace, issue.warp_id, issue.pc}, 4);
    // busy() reads committed state; latch the post-accept state.
    tlookup.commit();
    REQUIRE(tlookup.busy());

    // Cycles 0..23 post-accept: no result, still busy. Every intermediate cycle
    // must be checked -- a single boundary assertion would miss mid-flight leaks.
    for (uint32_t i = 0; i < 24; ++i) {
        REQUIRE(tlookup.busy());
        REQUIRE_FALSE(tlookup.current_has_result());
        tlookup.evaluate();
        tlookup.commit();
    }

    // Exactly at the 24th evaluate the result materialises and the unit
    // transitions busy -> result-buffered.
    REQUIRE_FALSE(tlookup.busy());
    REQUIRE(tlookup.current_has_result());
}

TEST_CASE("SfuUnit: current_busy blocks while busy and while result unconsumed", "[timing][sfu]") {
    Stats stats;
    SfuUnit tlookup(stats);
    auto issue = make_issue_output(i_type(16, 1, 0, 5, isa::OP_TLOOKUP));

    // Initially ready
    REQUIRE_FALSE(tlookup.current_busy());

    // Not ready while busy
    tlookup.accept(DispatchInput{issue.decoded, issue.trace, issue.warp_id, issue.pc}, 0);
    // current_busy() reads committed state; latch the post-accept state.
    tlookup.commit();
    REQUIRE(tlookup.current_busy());

    for (uint32_t i = 0; i < 24; ++i) {
        REQUIRE(tlookup.current_busy());
        tlookup.evaluate();
        tlookup.commit();
    }

    // Result is available but unconsumed -- still not ready
    REQUIRE(tlookup.current_has_result());
    REQUIRE(tlookup.current_busy());

    // consume_result() is a pure read; the result clears when the next
    // evaluate() assigns next_result_buffer_ fresh and commit() flips it. The
    // SKID rank (spec sec 4.7) then shadows the discarded entry for exactly one
    // further unfrozen edge, so the unit's drain occupancy — what the
    // panic-drain query reads — stays high across that edge.
    tlookup.consume_result();
    tlookup.evaluate();
    tlookup.commit();
    REQUIRE(tlookup.current_busy());
    REQUIRE_FALSE(tlookup.current_has_result());
    tlookup.evaluate();
    tlookup.commit();
    REQUIRE_FALSE(tlookup.current_busy());
}

// Binds claim #2: per-warp initiation interval.
//
// The spec's "2 lanes/cycle through an 8-stage lane pipeline" is an *intra-warp*
// structural claim internal to the SFU -- the timing model lumps the
// 32 lanes into a single 24-cycle countdown, so intra-warp pipelining is not
// exposed at the unit interface. What IS observable at this interface is the
// warp-level II: the unit has a single accept slot gated by
//     current_busy() = !busy_ && !result_buffer_.valid
// so a second warp cannot be accepted until (a) the prior 24-cycle countdown
// has completed AND (b) the result has been consumed and its SKID shadow has
// aged out (spec sec 4.7 — the drain-occupancy arm the panic query reads).
// Minimum per-warp II at this accessor is therefore 24 occupancy cycles +
// 1 consume cycle + 1 skid-clear cycle = 26 cycles. The ARCHITECTURAL issue
// spacing is unchanged by the skid: the scheduler predicts SFU availability
// from its own sfu_iteration_latency_ countdown and never polls this wire
// (only the panic-drain query does).
//
// Self-check: this test fails if the `busy_` arm of current_busy() is removed
// (the in-flight loop would see current_busy() == true), and fails if the
// `!result_buffer_.valid` arm is removed (the post-completion block would see
// current_busy() == true before consume_result()). A 0-cycle stub would also
// trip the in-flight loop on the very first iteration.
TEST_CASE("SfuUnit: per-warp initiation interval blocks second accept",
          "[timing][sfu]") {
    Stats stats;
    SfuUnit tlookup(stats);
    auto first = make_issue_output(i_type(16, 1, 0, 5, isa::OP_TLOOKUP), 0);
    auto second = make_issue_output(i_type(16, 1, 0, 6, isa::OP_TLOOKUP), 1);

    REQUIRE_FALSE(tlookup.current_busy());
    tlookup.accept(DispatchInput{first.decoded, first.trace, first.warp_id, first.pc}, 0);
    tlookup.commit();  // Latch post-accept state for current_busy() reads.

    // In-flight window: current_busy() must be false every cycle of the 24-cycle
    // countdown. This binds the `busy_` arm of the ready gate.
    for (uint32_t i = 0; i < 24; ++i) {
        REQUIRE(tlookup.current_busy());
        tlookup.evaluate();
        tlookup.commit();
    }

    // Countdown complete but result not yet consumed: current_busy() must still be
    // false. This binds the `!result_buffer_.valid` arm of the ready gate --
    // the unit cannot accept warp B while warp A's result sits unclaimed.
    REQUIRE(tlookup.current_has_result());
    REQUIRE(tlookup.current_busy());

    // Consume drain cycle unblocks the next accept; this is the "+1 consume
    // cycle" component of the warp-level II. consume_result() is a pure read;
    // the result clears via the next evaluate()+commit().
    auto wb1 = tlookup.consume_result();
    REQUIRE(wb1.warp_id == 0);
    REQUIRE(wb1.dest_reg == 5);
    tlookup.evaluate();
    tlookup.commit();
    // The result rank is empty but the skid still shadows the consumed entry.
    REQUIRE_FALSE(tlookup.current_has_result());
    REQUIRE(tlookup.current_busy());
    tlookup.evaluate();
    tlookup.commit();
    REQUIRE_FALSE(tlookup.current_busy());

    // Second accept now succeeds and runs its own independent 24-cycle
    // countdown -- confirming II is finite and the slot recycles cleanly.
    tlookup.accept(DispatchInput{second.decoded, second.trace, second.warp_id, second.pc}, 18);
    tlookup.commit();
    for (uint32_t i = 0; i < 24; ++i) {
        REQUIRE(tlookup.current_busy());
        REQUIRE_FALSE(tlookup.current_has_result());
        tlookup.evaluate();
        tlookup.commit();
    }
    REQUIRE(tlookup.current_has_result());
    auto wb2 = tlookup.consume_result();
    REQUIRE(wb2.warp_id == 1);
    REQUIRE(wb2.dest_reg == 6);
    REQUIRE(wb2.issue_cycle == 18);
}

TEST_CASE("SfuUnit: stats track busy_cycles=24 and instructions=1 per dispatch", "[timing][sfu]") {
    Stats stats;
    SfuUnit tlookup(stats);
    auto issue = make_issue_output(i_type(16, 1, 0, 5, isa::OP_TLOOKUP));

    REQUIRE(stats.sfu_stats.busy_cycles == 0);
    REQUIRE(stats.sfu_stats.instructions == 0);

    // tlookup_stats.instructions / .busy_cycles are incremented in commit()
    // (not in accept()/evaluate(), so a re-evaluated frozen cycle cannot
    // double-count). The unit's real lifecycle is evaluate()+commit() every
    // cycle; the assertions below observe the stats after commit(), where
    // they land.
    tlookup.accept(DispatchInput{issue.decoded, issue.trace, issue.warp_id, issue.pc}, 0);
    tlookup.commit();
    REQUIRE(stats.sfu_stats.instructions == 1);

    for (uint32_t i = 0; i < 24; ++i) {
        tlookup.evaluate();
        tlookup.commit();
    }
    REQUIRE(stats.sfu_stats.busy_cycles == 24);
    REQUIRE(stats.sfu_stats.instructions == 1);

    // Second dispatch -- stats should accumulate
    tlookup.consume_result();
    auto second = make_issue_output(i_type(16, 1, 0, 6, isa::OP_TLOOKUP));
    tlookup.accept(DispatchInput{second.decoded, second.trace, second.warp_id, second.pc}, 17);
    tlookup.commit();
    REQUIRE(stats.sfu_stats.instructions == 2);

    for (uint32_t i = 0; i < 24; ++i) {
        tlookup.evaluate();
        tlookup.commit();
    }
    REQUIRE(stats.sfu_stats.busy_cycles == 48);  // two dispatches x 24
    REQUIRE(stats.sfu_stats.instructions == 2);
}

TEST_CASE("SfuUnit: reset clears all state", "[timing][sfu]") {
    Stats stats;
    SfuUnit tlookup(stats);
    auto issue = make_issue_output(i_type(16, 1, 0, 5, isa::OP_TLOOKUP));

    // Put unit in the middle of processing
    tlookup.accept(DispatchInput{issue.decoded, issue.trace, issue.warp_id, issue.pc}, 0);
    tlookup.commit();
    for (uint32_t i = 0; i < 8; ++i) {
        tlookup.evaluate();
        tlookup.commit();
    }
    REQUIRE(tlookup.busy());

    tlookup.reset();
    REQUIRE_FALSE(tlookup.busy());
    REQUIRE(tlookup.current_cycles_remaining() == 0);
    REQUIRE_FALSE(tlookup.current_has_result());
    REQUIRE_FALSE(tlookup.current_busy());
}

TEST_CASE("SfuUnit: consume_result returns correct writeback metadata", "[timing][sfu]") {
    Stats stats;
    SfuUnit tlookup(stats);
    auto issue = make_issue_output(i_type(16, 1, 0, 7, isa::OP_TLOOKUP), 3, 0x100);

    tlookup.accept(DispatchInput{issue.decoded, issue.trace, issue.warp_id, issue.pc}, 42);

    // The unit->arbiter edge is REGISTERED — each cycle is evaluate()+commit(),
    // and consume_result() reads the committed result.
    for (uint32_t i = 0; i < 24; ++i) {
        tlookup.evaluate();
        tlookup.commit();
    }

    auto wb = tlookup.consume_result();
    REQUIRE(wb.valid);
    REQUIRE(wb.warp_id == 3);
    REQUIRE(wb.dest_reg == 7);
    REQUIRE(wb.source_unit == ExecUnit::SFU);
    REQUIRE(wb.pc == 0x100);
    REQUIRE(wb.issue_cycle == 42);
    REQUIRE(wb.values[0] == 0x1234);  // from make_issue_output
}

TEST_CASE("SfuUnit: active_warp and pending_entry accessors", "[timing][sfu]") {
    Stats stats;
    SfuUnit tlookup(stats);
    auto issue = make_issue_output(i_type(16, 1, 0, 5, isa::OP_TLOOKUP), 2);

    // Before accept: no active warp
    REQUIRE_FALSE(tlookup.active_warp().has_value());
    REQUIRE(tlookup.pending_entry() == nullptr);
    REQUIRE(tlookup.result_entry() == nullptr);

    tlookup.accept(DispatchInput{issue.decoded, issue.trace, issue.warp_id, issue.pc}, 0);
    // active_warp() / pending_entry() read committed state.
    tlookup.commit();
    REQUIRE(tlookup.active_warp().has_value());
    REQUIRE(tlookup.active_warp().value() == 2);
    REQUIRE(tlookup.pending_entry() != nullptr);
    REQUIRE(tlookup.pending_entry()->warp_id == 2);

    // Complete the operation
    for (uint32_t i = 0; i < 24; ++i) {
        tlookup.evaluate();
        tlookup.commit();
    }

    // No longer busy, so active_warp and pending_entry should be cleared
    REQUIRE_FALSE(tlookup.active_warp().has_value());
    REQUIRE(tlookup.pending_entry() == nullptr);
    // But result_entry should be available
    REQUIRE(tlookup.result_entry() != nullptr);
    REQUIRE(tlookup.result_entry()->warp_id == 2);

    // consume_result() is a pure read; result_entry() reads the committed
    // result buffer, which clears on the next evaluate()+commit().
    tlookup.consume_result();
    tlookup.evaluate();
    tlookup.commit();
    REQUIRE(tlookup.result_entry() == nullptr);
}

TEST_CASE("SfuUnit: get_type returns ExecUnit::SFU", "[timing][sfu]") {
    Stats stats;
    SfuUnit tlookup(stats);
    REQUIRE(tlookup.get_type() == ExecUnit::SFU);
}

TEST_CASE("LdStUnit: the select rank holds a walk for BEATS cycles and the push "
          "lands two cycles later",
          "[timing]") {
    Stats stats;
    // 8 AGUs over WARP_SIZE lanes: BEATS = 4, so the select rank is occupied
    // for four cycles, the drain runs in its own rank on the fifth, and the
    // entry reaches the FIFO on the sixth (spec sec 4.3, sec 5.1).
    LdStUnit ldst(8, 4, stats);
    // The addr-gen FIFO is a cross-stage RegFifo owned by TimingModel in
    // production; here we provide a local one and drive its commit explicitly
    // per fixture-pattern.
    RegFifo<AddrGenFIFOEntry> addr_gen_fifo;
    ldst.set_addr_gen_fifo(&addr_gen_fifo);
    REQUIRE(ldst.current_addr_gen_beats() == 4u);
    // The accept cadence is BEATS, not BEATS + 1: the drain cycle has a rank
    // of its own and does not hold the select rank.
    REQUIRE(ldst.current_addr_gen_latency() == 4u);

    auto op = make_issue_output(i_type(0, 1, isa::FUNCT3_LW, 5, isa::OP_LOAD));
    op.trace.is_load = true;

    auto step = [&]() {
        ldst.evaluate();
        ldst.commit();
        addr_gen_fifo.commit();
    };

    // Cycle A: the gate passes and the walk's first beat select rides this
    // cycle, leaving BEATS - 1 selects owed.
    ldst.accept(DispatchInput{op.decoded, op.trace, op.warp_id, op.pc}, 1);
    step();
    REQUIRE(ldst.current_busy());
    REQUIRE(ldst.current_cycles_remaining() == 3u);
    REQUIRE(ldst.current_fifo_empty());

    // Cycles A+1 and A+2: two more beat selects, the unit still occupied.
    step();
    REQUIRE(ldst.current_busy());
    REQUIRE(ldst.current_cycles_remaining() == 2u);
    step();
    REQUIRE(ldst.current_busy());
    REQUIRE(ldst.current_cycles_remaining() == 1u);

    // Cycle A+3: the last beat select. The entry leaves for the drain rank and
    // the select rank frees on this very edge — that is what makes the accept
    // cadence BEATS. A unit that held the select rank through the drain would
    // still be busy here.
    step();
    REQUIRE_FALSE(ldst.current_busy());
    REQUIRE(ldst.current_push_pending());
    REQUIRE(ldst.current_fifo_empty());

    // Cycle A+4 is the drain: the add rank finishes alone and the entry moves
    // to the push face — but has not been pushed yet.
    step();
    REQUIRE(ldst.current_push_pending());
    REQUIRE(ldst.current_fifo_empty());

    // Cycle A+5: the push lands. A unit that pushed on its last busy cycle
    // would have shown the entry two cycles early above.
    step();
    REQUIRE_FALSE(ldst.current_fifo_empty());
    REQUIRE_FALSE(ldst.current_push_pending());
}

TEST_CASE("LdStUnit: a full address FIFO holds the walk unstarted until a pop",
          "[timing]") {
    Stats stats;
    // Depth 1, so the second operation finds the queue full. Eight AGUs give
    // BEATS = 4, so the walk that follows the gate opening is observable.
    LdStUnit ldst(8, 1, stats);
    RegFifo<AddrGenFIFOEntry> addr_gen_fifo;
    ldst.set_addr_gen_fifo(&addr_gen_fifo);
    auto first = make_issue_output(i_type(0, 1, isa::FUNCT3_LW, 5, isa::OP_LOAD));
    first.trace.is_load = true;
    auto second = make_issue_output(i_type(4, 1, isa::FUNCT3_LW, 6, isa::OP_LOAD));
    second.trace.is_load = true;

    auto step = [&]() {
        ldst.evaluate();
        ldst.commit();
        addr_gen_fifo.commit();
    };

    // The first operation walks its four beats, frees the select rank, and
    // pushes two cycles after that.
    ldst.accept(DispatchInput{first.decoded, first.trace, first.warp_id, first.pc}, 1);
    step();
    step();
    step();
    step();
    REQUIRE_FALSE(ldst.current_busy());
    step();
    REQUIRE(ldst.current_fifo_empty());
    step();
    REQUIRE_FALSE(ldst.current_fifo_empty());

    // The second operation is accepted with the queue already full, so the
    // admission gate holds it with its walk UNSTARTED — the property that
    // makes the push face guaranteed-accept. A gate placed after the walk
    // instead would show the countdown running here.
    ldst.accept(DispatchInput{second.decoded, second.trace, second.warp_id, second.pc}, 6);
    step();
    REQUIRE(ldst.current_busy());
    REQUIRE(ldst.current_gate_held());
    REQUIRE(ldst.current_cycles_remaining() == 0u);

    // The consumer (coalescing) stages a pop on the cross-stage FIFO. The
    // staged pop does not apply to the committed deque until addr_gen_fifo.
    // commit() at the end of this tick; ldst.evaluate() therefore still sees
    // current_size() == fifo_depth_ this cycle and cannot start (the
    // documented one-cycle bubble when the FIFO is full and the consumer pops
    // same-tick — mirrors the cross-stage hardware semantics of the production
    // sweep).
    addr_gen_fifo.stage_pop();
    step();
    REQUIRE(ldst.current_fifo_empty());
    REQUIRE(ldst.current_gate_held());

    // Next tick: the gate sees an empty committed FIFO and the walk starts,
    // owing BEATS - 1 further selects.
    step();
    REQUIRE(ldst.current_busy());
    REQUIRE_FALSE(ldst.current_gate_held());
    REQUIRE(ldst.current_cycles_remaining() == 3u);
    // The remaining three beat selects free the select rank...
    step();
    step();
    step();
    REQUIRE_FALSE(ldst.current_busy());
    REQUIRE(ldst.current_fifo_empty());
    // ...then the drain cycle, then the push.
    step();
    REQUIRE(ldst.current_fifo_empty());
    step();
    REQUIRE_FALSE(ldst.current_fifo_empty());
}

TEST_CASE("MemoryInterface: fixed latency responses preserve submission order", "[timing]") {
    Stats stats;
    FixedLatencyMemory mem_if(2, stats);
    // The cross-stage response / write-ack RegFifos are TimingModel-owned in
    // production; here we own them locally and drive their commit() in
    // lockstep with mem_if.commit().
    RegFifo<MemoryResponse> mem_responses;
    RegFifo<MemoryResponse> mem_write_acks;
    mem_if.set_response_queues(&mem_responses, &mem_write_acks);
    auto commit_all = [&]() {
        mem_if.commit();
        mem_responses.commit();
        mem_write_acks.commit();
    };

    mem_if.submit_read(10, 1);
    mem_if.submit_write(20);
    // submit_read/submit_write stage onto in_flight_.next_mut(); commit flips
    // next_ -> current_ before is_idle reads in_flight_.current().
    commit_all();
    REQUIRE_FALSE(mem_if.is_idle());

    // First tick: latency starts at 2, decrements to 1 → no completion yet.
    mem_if.evaluate();
    commit_all();
    REQUIRE_FALSE(mem_if.next_has_response());
    // Second tick: latency reaches 0; stage_push lands in mem_responses /
    // mem_write_acks at this tick's commit.
    mem_if.evaluate();
    commit_all();
    REQUIRE(mem_if.next_has_response());

    // Reads complete on the response channel.
    auto first = mem_if.current_response_front();
    mem_if.stage_response_pop();
    REQUIRE_FALSE(first.is_write);
    REQUIRE(first.line_addr == 10);
    REQUIRE(first.mshr_id == 1);
    mem_responses.commit();  // apply the staged pop
    REQUIRE_FALSE(mem_if.next_has_response());

    // Writes complete on the separate write-ack channel.
    REQUIRE(mem_if.current_has_write_ack());
    auto second = mem_if.current_write_ack_front();
    mem_if.stage_write_ack_pop();
    REQUIRE(second.is_write);
    REQUIRE(second.line_addr == 20);
    mem_write_acks.commit();
    REQUIRE(mem_if.is_idle());
}

TEST_CASE("MemoryInterface: external-read-latency counters accumulate completed reads only",
          "[timing]") {
    // Stats::external_read_latency_total / _count back the fixed-backend
    // calibration to the DRAMSim3 mean (UNTESTED log). The fixed backend adds
    // exactly `latency_` per completed READ and nothing for writes (writes
    // retire on the separate write-ack channel, which the accumulation path in
    // evaluate_fabric() deliberately skips). Pin that arithmetic directly.
    Stats stats;
    constexpr uint32_t kLatency = 5;
    FixedLatencyMemory mem_if(kLatency, stats);
    RegFifo<MemoryResponse> mem_responses;
    RegFifo<MemoryResponse> mem_write_acks;
    mem_if.set_response_queues(&mem_responses, &mem_write_acks);
    auto commit_all = [&]() {
        mem_if.commit();
        mem_responses.commit();
        mem_write_acks.commit();
    };

    constexpr uint32_t kReads = 3;
    constexpr uint32_t kWrites = 2;
    for (uint32_t i = 0; i < kReads; ++i) mem_if.submit_read(0x100 + i * 4, i);
    for (uint32_t i = 0; i < kWrites; ++i) mem_if.submit_write(0x200 + i * 4);
    commit_all();

    // Counters stay clear until a request actually completes.
    CHECK(stats.external_read_latency_count == 0u);
    CHECK(stats.external_read_latency_total == 0u);

    // Pump past the fixed latency so every in-flight request retires.
    for (uint32_t i = 0; i < kLatency + 2; ++i) {
        mem_if.evaluate();
        commit_all();
    }

    // Reads only: count == number of reads; total == reads * fixed latency.
    CHECK(stats.external_read_latency_count == kReads);
    CHECK(stats.external_read_latency_total ==
          static_cast<uint64_t>(kReads) * kLatency);
    // The submit-time counters corroborate the read/write split.
    CHECK(stats.external_memory_reads == kReads);
    CHECK(stats.external_memory_writes == kWrites);
}

TEST_CASE("SfuUnit: occupies the unit for exactly compute_sfu_occupancy(kNumSfuLanes) cycles",
          "[timing]") {
    // Spec §2.3.4/§4.5 model the SFU as a pipelined unit reading 2 lanes/cycle
    // through an 8-stage lane pipeline: ceil(32/2) drain groups +
    // SFU_PIPE_DEPTH = 24 cycles at the default lanes. The timing model
    // collapses the 32 lanes into a single countdown, so the only observable
    // contract at the unit interface is the 24-cycle aggregate occupancy. Pin it directly: the unit
    // stays busy and surfaces no result until exactly compute_sfu_occupancy(kNumSfuLanes) evaluates
    // after accept, and the collapsed countdown preserves the per-lane payload.
    Stats stats;
    SfuUnit tlu(stats);

    DispatchInput in;
    in.decoded = Decoder::decode(i_type(0, 1, 0, 5, isa::OP_TLOOKUP));
    in.warp_id = 0;
    in.pc = 0;
    in.trace.results.fill(0xABCD);

    // accept() must run AFTER seed_next(): the iterative unit's seed_all()
    // copies current_ -> next_, which would otherwise clobber a pre-seed accept.
    tlu.seed_next();
    tlu.accept(in, /*cycle=*/0);
    tlu.evaluate();
    tlu.commit();
    REQUIRE(tlu.busy());
    REQUIRE(tlu.active_warp() == std::optional<uint32_t>(0));

    uint32_t evaluates = 1;  // the cycle-0 evaluate above
    bool result_ready = tlu.current_has_result();
    for (uint32_t c = 1; !result_ready && c < compute_sfu_occupancy(kNumSfuLanes) + 4; ++c) {
        tlu.seed_next();
        tlu.evaluate();
        tlu.commit();
        ++evaluates;
        result_ready = tlu.current_has_result();
        if (!result_ready) {
            CHECK(tlu.busy());  // iterative: still occupied, cannot take new work
        }
    }
    REQUIRE(result_ready);
    CHECK(evaluates == compute_sfu_occupancy(kNumSfuLanes));          // 24-cycle aggregate latency
    CHECK(tlu.current_cycles_remaining() == 0u);

    // The collapsed countdown preserves the full 32-lane payload end to end.
    const WritebackEntry result = tlu.consume_result();
    CHECK(result.warp_id == 0u);
    CHECK(result.dest_reg == 5u);
    CHECK(result.source_unit == ExecUnit::SFU);
    CHECK(result.values[0] == 0xABCDu);
    CHECK(result.values[WARP_SIZE - 1] == 0xABCDu);
}

TEST_CASE("WritebackArbiter: fixed-priority load preempts a fixed-latency unit", "[timing]") {
    // Fixed-priority arbitration. A variable-latency load (the gather buffer,
    // here a QueuedWritebackSource with get_type()==LDST) wins the writeback
    // port over a fixed-latency unit. When both present a result the same
    // cycle, the fixed-latency unit is preempted and the arbiter raises the
    // stall equation — which is REGISTERED, so the freeze lands on the NEXT
    // cycle (spec sec 4.7). The equation is observable only as a delta on
    // Stats::fixed_writeback_preempted_cycles during the arbitration cycle;
    // the freeze as current_writeback_stalled() on the cycle after. The
    // scoreboard clear runs on its own registered rank: a grant at cycle G
    // registers into the arbiter's committed entry and its clear is staged
    // from that rank at the top of the next evaluate, so the register reads
    // free from G+2 (spec sec 4.7, sec 8).
    Stats stats;
    Scoreboard scoreboard;
    WritebackArbiter arbiter(scoreboard, stats);
    StubExecutionUnit alu(ExecUnit::ALU);          // fixed-latency
    QueuedWritebackSource load(ExecUnit::LDST);    // variable-latency
    arbiter.add_source(&alu);
    arbiter.add_source(&load);

    scoreboard.seed_next();
    scoreboard.set_pending(0, 5);
    scoreboard.set_pending(0, 6);
    scoreboard.commit();

    alu.set_result(0, 5);
    WritebackEntry load_entry;
    load_entry.valid = true;
    load_entry.warp_id = 0;
    load_entry.dest_reg = 6;
    load_entry.source_unit = ExecUnit::LDST;
    load.enqueue(load_entry);

    // Cycle 0: both present a result — the load wins, the ALU is preempted.
    // The freeze has NOT landed yet: the equation raised here is registered.
    REQUIRE_FALSE(arbiter.current_writeback_stalled());
    scoreboard.seed_next();
    arbiter.evaluate();
    REQUIRE(stats.fixed_writeback_preempted_cycles == 1);  // ALU preempted
    arbiter.commit();
    scoreboard.commit();
    REQUIRE(arbiter.current_committed_entry().has_value());
    REQUIRE(arbiter.current_committed_entry()->dest_reg == 6);  // load retired
    REQUIRE(scoreboard.current_pending(0, 6));                  // clear rides the next evaluate
    REQUIRE(scoreboard.current_pending(0, 5));                  // ALU still pending

    // Cycle 1: the freeze lands here. The writeback PORT is outside the freeze
    // domain, so the held fixed writeback drains on this very cycle — the port
    // schedule is what it would be with no stall at all (in the real machine
    // the entry is presented from the producing unit's skid rank; here the stub
    // holds it directly).
    REQUIRE(arbiter.current_writeback_stalled());
    scoreboard.seed_next();
    arbiter.evaluate();
    arbiter.commit();
    scoreboard.commit();
    REQUIRE(arbiter.current_committed_entry().has_value());
    REQUIRE(arbiter.current_committed_entry()->dest_reg == 5);
    REQUIRE_FALSE(scoreboard.current_pending(0, 6));       // the load's clear lands here
    REQUIRE(scoreboard.current_pending(0, 5));             // this grant's clear is next cycle
    REQUIRE(stats.fixed_writeback_preempted_cycles == 1);  // no second event

    // Cycle 2: nothing contends, so the registered stall de-asserts, and the
    // fixed drain's clear lands on this idle cycle.
    REQUIRE_FALSE(arbiter.current_writeback_stalled());
    scoreboard.seed_next();
    arbiter.evaluate();
    arbiter.commit();
    scoreboard.commit();
    REQUIRE_FALSE(scoreboard.current_pending(0, 5));
    // Exactly one frozen cycle per arbitration event, by construction.
    REQUIRE(stats.writeback_frozen_cycles == 1);
}

TEST_CASE("WritebackArbiter: first-registered LDST source wins; loser holds and "
          "retires next cycle",
          "[timing]") {
    // New deterministic single-winner pick across LDST-typed sources (post
    // shared-memory landing). Two LDST sources both presenting a result the
    // SAME cycle: exactly one retires, chosen by registration order. The
    // loser's consume_result() is NOT called — for both LDST sources
    // consume_result() is a pure read on the next-cycle release wire, so the
    // result remains valid and re-presents the next cycle. No double-retire;
    // no global writeback stall (the stall is only triggered by a DUE
    // fixed/divide writeback being preempted by an LDST, not by a second LDST
    // contender).
    Stats stats;
    Scoreboard scoreboard;
    WritebackArbiter arbiter(scoreboard, stats);
    QueuedWritebackSource first_source(ExecUnit::LDST);
    QueuedWritebackSource second_source(ExecUnit::LDST);
    // Registration order encodes priority: first_source is added first and
    // must win the same-cycle contention.
    arbiter.add_source(&first_source);
    arbiter.add_source(&second_source);

    scoreboard.seed_next();
    scoreboard.set_pending(0, 5);
    scoreboard.set_pending(0, 6);
    scoreboard.commit();

    WritebackEntry first_entry;
    first_entry.valid = true;
    first_entry.warp_id = 0;
    first_entry.dest_reg = 5;
    first_entry.source_unit = ExecUnit::LDST;
    first_source.enqueue(first_entry);

    WritebackEntry second_entry;
    second_entry.valid = true;
    second_entry.warp_id = 0;
    second_entry.dest_reg = 6;
    second_entry.source_unit = ExecUnit::LDST;
    second_source.enqueue(second_entry);

    // Pre-check both have results staged so any wrong-winner result is
    // unambiguously the arbiter's choice (not a stub-setup ordering effect).
    REQUIRE(first_source.current_has_result());
    REQUIRE(second_source.current_has_result());
    REQUIRE(arbiter.ready_source_count() == 2);

    scoreboard.seed_next();
    arbiter.evaluate();
    arbiter.commit();
    scoreboard.commit();
    REQUIRE(arbiter.current_committed_entry().has_value());
    // Deterministic: the FIRST registered source wins.
    REQUIRE(arbiter.current_committed_entry()->dest_reg == 5);
    // Both bits are still pending: the grant registers here and its clear is
    // staged from the committed rank at the next evaluate (spec sec 4.7,
    // sec 8).
    REQUIRE(scoreboard.current_pending(0, 5));
    REQUIRE(scoreboard.current_pending(0, 6));  // second still pending
    // No global writeback stall: a load contending with another load is not a
    // DUE fixed-writeback preemption. Only fixed-vs-load preemption raises
    // the stall equation.
    REQUIRE(stats.fixed_writeback_preempted_cycles == 0);
    // Loser's consume_result() was NOT called; it must still have its result
    // (no double-retire, no silent drop).
    REQUIRE(second_source.current_has_result());
    // Exactly one entry retired this cycle.
    REQUIRE(arbiter.ready_source_count() == 1);

    // Next cycle: the loser is alone; it retires. This is also the cycle on
    // which a stall raised by the contended cycle would have surfaced — the
    // registered rank makes "no stall" a claim about the FOLLOWING cycle.
    REQUIRE_FALSE(arbiter.current_writeback_stalled());
    scoreboard.seed_next();
    arbiter.evaluate();
    arbiter.commit();
    scoreboard.commit();
    REQUIRE(arbiter.current_committed_entry().has_value());
    REQUIRE(arbiter.current_committed_entry()->dest_reg == 6);
    REQUIRE_FALSE(scoreboard.current_pending(0, 5));  // the winner's clear lands here
    REQUIRE(scoreboard.current_pending(0, 6));        // the loser's follows next cycle
    REQUIRE_FALSE(second_source.current_has_result());
    // One cycle past the last contention: still no freeze anywhere, and the
    // loser's clear lands on this idle cycle.
    REQUIRE_FALSE(arbiter.current_writeback_stalled());
    scoreboard.seed_next();
    arbiter.evaluate();
    arbiter.commit();
    scoreboard.commit();
    REQUIRE_FALSE(scoreboard.current_pending(0, 6));
    REQUIRE(stats.writeback_frozen_cycles == 0);
}

TEST_CASE("WritebackArbiter: fixed-priority drains one fixed-latency source per cycle",
          "[timing]") {
    // Arbitration is fixed-priority. The scheduler's binding writeback bitmap
    // guarantees at most one fixed-latency source presents a result on any
    // cycle, so the arbiter never sees a fixed-vs-fixed tie. This test drives
    // a single fixed-latency source per cycle (the bitmap invariant) and
    // verifies the arbiter retires it.
    Stats stats;
    Scoreboard scoreboard;
    WritebackArbiter arbiter(scoreboard, stats);
    StubExecutionUnit alu(ExecUnit::ALU);
    StubExecutionUnit mul(ExecUnit::MULTIPLY);
    StubExecutionUnit div(ExecUnit::DIVIDE);
    arbiter.add_source(&alu);
    arbiter.add_source(&mul);
    arbiter.add_source(&div);

    scoreboard.seed_next();
    scoreboard.set_pending(0, 10);
    scoreboard.set_pending(0, 11);
    scoreboard.set_pending(0, 12);
    scoreboard.commit();

    struct Step { StubExecutionUnit* src; uint8_t reg; ExecUnit unit; };
    std::array<Step, 3> steps{{{&alu, 10, ExecUnit::ALU},
                               {&mul, 11, ExecUnit::MULTIPLY},
                               {&div, 12, ExecUnit::DIVIDE}}};
    // The scoreboard clear runs one rank behind the grant (spec sec 4.7,
    // sec 8): each drain's register goes free on the FOLLOWING cycle, so the
    // loop checks the previous step's clear beside this step's grant.
    uint8_t previous_reg = 0;
    bool has_previous = false;
    for (const auto& step : steps) {
        step.src->set_result(0, step.reg);
        REQUIRE_FALSE(arbiter.current_writeback_stalled());  // no load contending
        scoreboard.seed_next();
        arbiter.evaluate();
        arbiter.commit();
        scoreboard.commit();
        REQUIRE(arbiter.current_committed_entry().has_value());
        REQUIRE(arbiter.current_committed_entry()->source_unit == step.unit);
        REQUIRE(scoreboard.current_pending(0, step.reg));
        if (has_previous) {
            REQUIRE_FALSE(scoreboard.current_pending(0, previous_reg));
        }
        previous_reg = step.reg;
        has_previous = true;
    }
    // One cycle past the last drain: the registered rank of the final cycle is
    // checked too, so a spurious stall cannot hide at the end of the loop, and
    // the last drain's clear lands on this idle cycle.
    REQUIRE_FALSE(arbiter.current_writeback_stalled());
    scoreboard.seed_next();
    arbiter.evaluate();
    arbiter.commit();
    scoreboard.commit();
    REQUIRE_FALSE(scoreboard.current_pending(0, previous_reg));
    REQUIRE(stats.fixed_writeback_preempted_cycles == 0);
    REQUIRE(stats.writeback_frozen_cycles == 0);
}

TEST_CASE("WritebackArbiter: fixed-priority scan picks the one ready fixed source", "[timing]") {
    // With only one fixed-latency source ready (the bitmap invariant), the
    // arbiter scans the source list and retires it regardless of position —
    // an unready source ahead of it does not idle the arbiter.
    Stats stats;
    Scoreboard scoreboard;
    WritebackArbiter arbiter(scoreboard, stats);
    StubExecutionUnit alu(ExecUnit::ALU);
    StubExecutionUnit mul(ExecUnit::MULTIPLY);
    StubExecutionUnit div(ExecUnit::DIVIDE);
    arbiter.add_source(&alu);
    arbiter.add_source(&mul);
    arbiter.add_source(&div);

    scoreboard.seed_next();
    scoreboard.set_pending(0, 20);
    scoreboard.commit();

    // Only DIVIDE has a result — arbiter must scan past ALU/MUL and pick it.
    div.set_result(0, 20);

    scoreboard.seed_next();
    arbiter.evaluate();
    arbiter.commit();
    scoreboard.commit();

    REQUIRE(arbiter.current_committed_entry().has_value());
    REQUIRE(arbiter.current_committed_entry()->source_unit == ExecUnit::DIVIDE);
    // The grant registers here; its clear is staged from the committed rank at
    // the next evaluate (spec sec 4.7, sec 8).
    REQUIRE(scoreboard.current_pending(0, 20));

    // No load contended, so no equation fired — checked on the following cycle,
    // which is where a registered stall would land. That cycle also stages the
    // grant's clear.
    REQUIRE_FALSE(arbiter.current_writeback_stalled());
    scoreboard.seed_next();
    arbiter.evaluate();
    arbiter.commit();
    scoreboard.commit();
    REQUIRE_FALSE(scoreboard.current_pending(0, 20));
    REQUIRE(stats.writeback_frozen_cycles == 0);
}

// ---------------------------------------------------------------------------
// Instruction buffer depth-3 default: adversarial tests
// ---------------------------------------------------------------------------

TEST_CASE("InstructionBuffer: default SimConfig has depth 3", "[ibuffer]") {
    SimConfig cfg;
    REQUIRE(cfg.instruction_buffer_depth == 3);
}

TEST_CASE("InstructionBuffer: default WarpState creates buffer of depth 3", "[ibuffer]") {
    WarpState ws;
    REQUIRE(ws.instr_buffer.capacity() == 3);
    REQUIRE(ws.instr_buffer.is_empty());
    REQUIRE_FALSE(ws.instr_buffer.is_full());
}

TEST_CASE("InstructionBuffer: accepts exactly 3 entries then reports full", "[ibuffer]") {
    InstructionBuffer buf(3);
    REQUIRE(buf.capacity() == 3);

    buf.push(BufferEntry{});
    REQUIRE(buf.size() == 1);
    REQUIRE_FALSE(buf.is_full());

    buf.push(BufferEntry{});
    REQUIRE(buf.size() == 2);
    REQUIRE_FALSE(buf.is_full());

    buf.push(BufferEntry{});
    REQUIRE(buf.size() == 3);
    REQUIRE(buf.is_full());

    // 4th push must be silently dropped (backpressure)
    buf.push(BufferEntry{});
    REQUIRE(buf.size() == 3);
    REQUIRE(buf.is_full());
}

TEST_CASE("InstructionBuffer: depth-1 boundary — 2 entries not full, 3 entries full", "[ibuffer]") {
    InstructionBuffer buf(3);

    buf.push(BufferEntry{});
    buf.push(BufferEntry{});
    REQUIRE(buf.size() == 2);
    REQUIRE_FALSE(buf.is_full());

    buf.push(BufferEntry{});
    REQUIRE(buf.size() == 3);
    REQUIRE(buf.is_full());
}

TEST_CASE("InstructionBuffer: drain one from full restores space", "[ibuffer]") {
    InstructionBuffer buf(3);
    buf.push(BufferEntry{});
    buf.push(BufferEntry{});
    buf.push(BufferEntry{});
    REQUIRE(buf.is_full());

    buf.pop();
    REQUIRE(buf.size() == 2);
    REQUIRE_FALSE(buf.is_full());
    REQUIRE_FALSE(buf.is_empty());

    // Can accept another entry after draining
    buf.push(BufferEntry{});
    REQUIRE(buf.size() == 3);
    REQUIRE(buf.is_full());
}

TEST_CASE("InstructionBuffer: flush from full empties completely", "[ibuffer]") {
    InstructionBuffer buf(3);
    buf.push(BufferEntry{});
    buf.push(BufferEntry{});
    buf.push(BufferEntry{});
    REQUIRE(buf.is_full());

    buf.flush();
    REQUIRE(buf.is_empty());
    REQUIRE(buf.size() == 0);
    REQUIRE_FALSE(buf.is_full());
}

TEST_CASE("InstructionBuffer: FIFO ordering preserved through depth-3 buffer", "[ibuffer]") {
    InstructionBuffer buf(3);

    BufferEntry e0{};
    e0.pc = 0x100;
    BufferEntry e1{};
    e1.pc = 0x104;
    BufferEntry e2{};
    e2.pc = 0x108;

    buf.push(e0);
    buf.push(e1);
    buf.push(e2);

    REQUIRE(buf.front().pc == 0x100);
    buf.pop();
    REQUIRE(buf.front().pc == 0x104);
    buf.pop();
    REQUIRE(buf.front().pc == 0x108);
    buf.pop();
    REQUIRE(buf.is_empty());
}

TEST_CASE("Fetch: warp with 2 of 3 buffer slots filled is still eligible", "[ibuffer][timing]") {
    Stats stats;
    StaticDirectionalBranchPredictor predictor;
    InstructionMemory imem(64);
    imem.write(0, i_type(7, 0, isa::FUNCT3_ADD_SUB, 5, isa::OP_ALU_I));

    std::vector<WarpState> warps;
    warps.emplace_back(3);  // depth 3
    warps[0].reset(0);

    // Fill 2 of 3 slots — warp should still be eligible
    warps[0].instr_buffer.push(BufferEntry{});
    warps[0].instr_buffer.push(BufferEntry{});
    REQUIRE(warps[0].instr_buffer.size() == 2);
    REQUIRE_FALSE(warps[0].instr_buffer.is_full());

    FetchStage fetch(1, warps.data(), imem, predictor, stats);
    fetch.evaluate();
    fetch.commit();
    REQUIRE(fetch.current_output().has_value());
}

TEST_CASE("Fetch: warp with 3 of 3 buffer slots filled is skipped", "[ibuffer][timing]") {
    Stats stats;
    StaticDirectionalBranchPredictor predictor;
    InstructionMemory imem(64);
    imem.write(0, i_type(7, 0, isa::FUNCT3_ADD_SUB, 5, isa::OP_ALU_I));

    std::vector<WarpState> warps;
    warps.emplace_back(3);  // depth 3
    warps[0].reset(0);

    // Fill all 3 slots — warp should be skipped
    warps[0].instr_buffer.push(BufferEntry{});
    warps[0].instr_buffer.push(BufferEntry{});
    warps[0].instr_buffer.push(BufferEntry{});
    REQUIRE(warps[0].instr_buffer.is_full());

    FetchStage fetch(1, warps.data(), imem, predictor, stats);
    fetch.evaluate();
    fetch.commit();
    REQUIRE_FALSE(fetch.current_output().has_value());
}

TEST_CASE("Fetch: decode-pending warp with 2 of 3 slots treated as full", "[ibuffer][timing]") {
    // Per spec: if decode has a pending instruction targeting warp W and W's
    // buffer has only one free slot, fetch treats W's buffer as full.
    Stats stats;
    StaticDirectionalBranchPredictor predictor;
    InstructionMemory imem(64);
    imem.write(0, i_type(7, 0, isa::FUNCT3_ADD_SUB, 5, isa::OP_ALU_I));

    std::vector<WarpState> warps;
    warps.emplace_back(3);  // depth 3
    warps[0].reset(0);

    // 2 entries in buffer + 1 pending from decode = effectively full
    warps[0].instr_buffer.push(BufferEntry{});
    warps[0].instr_buffer.push(BufferEntry{});
    REQUIRE(warps[0].instr_buffer.size() == 2);

    FetchStage fetch(1, warps.data(), imem, predictor, stats);
    fetch.set_decode_pending_warp_override(0);

    fetch.evaluate();
    fetch.commit();
    REQUIRE_FALSE(fetch.current_output().has_value());
}

TEST_CASE("Fetch: decode-pending warp with 1 of 3 slots is still eligible", "[ibuffer][timing]") {
    // 1 entry + 1 pending = 2, which is less than capacity 3 — should be eligible
    Stats stats;
    StaticDirectionalBranchPredictor predictor;
    InstructionMemory imem(64);
    imem.write(0, i_type(7, 0, isa::FUNCT3_ADD_SUB, 5, isa::OP_ALU_I));

    std::vector<WarpState> warps;
    warps.emplace_back(3);  // depth 3
    warps[0].reset(0);

    warps[0].instr_buffer.push(BufferEntry{});
    REQUIRE(warps[0].instr_buffer.size() == 1);

    FetchStage fetch(1, warps.data(), imem, predictor, stats);
    fetch.set_decode_pending_warp_override(0);

    fetch.evaluate();
    fetch.commit();
    REQUIRE(fetch.current_output().has_value());
}

TEST_CASE("InstructionBuffer: repeated fill-drain cycles at depth 3", "[ibuffer]") {
    InstructionBuffer buf(3);

    for (uint32_t cycle = 0; cycle < 5; ++cycle) {
        // Fill to capacity
        for (uint32_t i = 0; i < 3; ++i) {
            BufferEntry e{};
            e.pc = static_cast<uint32_t>(cycle * 12 + i * 4);
            buf.push(e);
        }
        REQUIRE(buf.is_full());
        REQUIRE(buf.size() == 3);

        // Drain completely
        for (uint32_t i = 0; i < 3; ++i) {
            REQUIRE_FALSE(buf.is_empty());
            buf.pop();
        }
        REQUIRE(buf.is_empty());
    }
}

TEST_CASE("WarpState: explicit depth override still works", "[ibuffer]") {
    // Verify that constructing with a non-default depth is honored
    WarpState ws2(2);
    REQUIRE(ws2.instr_buffer.capacity() == 2);

    WarpState ws5(5);
    REQUIRE(ws5.instr_buffer.capacity() == 5);

    // Depth 1 edge case
    WarpState ws1(1);
    REQUIRE(ws1.instr_buffer.capacity() == 1);
    ws1.instr_buffer.push(BufferEntry{});
    REQUIRE(ws1.instr_buffer.is_full());
}

// ---------------------------------------------------------------------------
// Buffer-depth -> scheduler stall-tolerance binding
//
// Spec §4.2: "A depth of 3 provides more tolerance for fetch stalls and branch
// shadow periods, keeping the warp scheduler fed even when the frontend
// experiences transient disruptions."
//
// The container-plumbing tests above would still pass if the architectural
// default depth were silently reduced (e.g., to 1). These tests bind the
// depth value to an observable timing outcome: with fetch totally stalled,
// the scheduler can sustain exactly `capacity` back-to-back issues from a
// pre-filled warp before reporting BUFFER_EMPTY.
// ---------------------------------------------------------------------------

namespace {
void push_addi(WarpState& ws, uint32_t pc, uint32_t rd) {
    BufferEntry e;
    e.decoded = Decoder::decode(i_type(1, 0, isa::FUNCT3_ADD_SUB, rd, isa::OP_ALU_I));
    e.warp_id = 0;
    e.pc = pc;
    ws.instr_buffer.push(e);
}
} // namespace

TEST_CASE("Depth-3 buffer sustains exactly 3 issues across a full fetch stall",
          "[ibuffer][timing]") {
    // With fetch producing nothing (no refill), a depth-N buffer that starts
    // full lets the scheduler issue exactly N instructions before starving.
    // This directly binds the depth-3 architectural default to shadow-tolerance
    // behavior — if depth were changed to 1, only 1 issue would occur before
    // BUFFER_EMPTY and this test would fail.
    SimConfig config;
    config.num_warps = 1;
    config.start_pc = 0;
    FunctionalModel func_model(config);
    Stats stats;
    Scoreboard scoreboard;

    std::vector<WarpState> warps;
    warps.emplace_back(3);  // depth 3 — matches SimConfig default
    warps[0].reset(0);

    push_addi(warps[0], 0x0, 5);
    push_addi(warps[0], 0x4, 6);
    push_addi(warps[0], 0x8, 7);
    REQUIRE(warps[0].instr_buffer.is_full());

    // Mirror the in-memory image so FunctionalModel::execute doesn't trap.
    func_model.instruction_memory().write(0, i_type(1, 0, isa::FUNCT3_ADD_SUB, 5, isa::OP_ALU_I));
    func_model.instruction_memory().write(1, i_type(1, 0, isa::FUNCT3_ADD_SUB, 6, isa::OP_ALU_I));
    func_model.instruction_memory().write(2, i_type(1, 0, isa::FUNCT3_ADD_SUB, 7, isa::OP_ALU_I));

    BranchShadowTracker branch_tracker;
    WarpScheduler scheduler(1, warps.data(), func_model, stats);
    // The scoreboard and branch_tracker are wired via set_dependencies(); the
    // scheduler predicts unit availability from its own issue scoreboard.
    // ldst null -> the LDST FIFO gate sees an empty FIFO.
    scheduler.set_dependencies(&scoreboard, &branch_tracker, nullptr);

    auto step = [&]() {
        scoreboard.seed_next();
        scheduler.evaluate();
        scheduler.commit();
        // The scheduler stages the pop; drive the per-warp
        // instr_buffer.commit() to apply it (bypass-tick() fixture pattern).
        warps[0].instr_buffer.commit();
    };

    // The issue stage is three ranks deep (spec sec 4.3): the ELIG rank of one
    // cycle judges the candidate the SELECT rank of the next picks, and the
    // ACT rank of the third puts the pick on the issue face. This first cycle
    // is the warm-up ELIG — its SELECT reads the reset verdict rank, so it
    // reports BUFFER_EMPTY before any candidate has been judged. The
    // starvation this test is about is the count that lands once the buffered
    // entries are gone, so it is measured as a delta from here.
    step();
    REQUIRE_FALSE(scheduler.current_output().has_value());
    REQUIRE(stats.total_instructions_issued == 0);
    const uint64_t starved_before = stats.warp_stall_buffer_empty[0];

    // No fetch is running — the buffer will not be refilled. Three SELECT
    // cycles must each produce an ISSUED, one per buffered entry, and the
    // fourth must report BUFFER_EMPTY with no issue.
    for (uint32_t cycle = 0; cycle < 3; ++cycle) {
        step();
        REQUIRE(stats.total_instructions_issued == cycle + 1);
        REQUIRE(scheduler.current_diagnostics()[0] == SchedulerIssueOutcome::ISSUED);
        // The face carries the PREVIOUS pick, so it is still empty on the
        // first of the three.
        REQUIRE(scheduler.current_output().has_value() == (cycle > 0));
    }
    REQUIRE(stats.warp_stall_buffer_empty[0] == starved_before);

    // The fourth SELECT starves; the face still carries the third pick's ACT.
    step();
    REQUIRE(stats.total_instructions_issued == 3);
    REQUIRE(scheduler.current_output().has_value());
    REQUIRE(scheduler.current_diagnostics()[0] == SchedulerIssueOutcome::BUFFER_EMPTY);
    REQUIRE(stats.warp_stall_buffer_empty[0] == starved_before + 1);

    // One cycle later the face drains too and nothing follows it.
    step();
    REQUIRE_FALSE(scheduler.current_output().has_value());
    REQUIRE(stats.total_instructions_issued == 3);
}

TEST_CASE("Depth-1 buffer starves immediately after one issue under fetch stall",
          "[ibuffer][timing]") {
    // Control case: with depth 1 and fetch stalled, the scheduler starves
    // after a single issue. Paired with the depth-3 test above, this proves
    // that shadow tolerance is a direct function of buffer depth.
    SimConfig config;
    config.num_warps = 1;
    config.start_pc = 0;
    FunctionalModel func_model(config);
    Stats stats;
    Scoreboard scoreboard;

    std::vector<WarpState> warps;
    warps.emplace_back(1);  // depth 1 — single-entry buffer
    warps[0].reset(0);

    push_addi(warps[0], 0x0, 5);
    REQUIRE(warps[0].instr_buffer.is_full());

    func_model.instruction_memory().write(0, i_type(1, 0, isa::FUNCT3_ADD_SUB, 5, isa::OP_ALU_I));

    BranchShadowTracker branch_tracker;
    WarpScheduler scheduler(1, warps.data(), func_model, stats);
    // The scoreboard and branch_tracker are wired via set_dependencies(); the
    // scheduler predicts unit availability from its own issue scoreboard.
    // ldst null -> the LDST FIFO gate sees an empty FIFO.
    scheduler.set_dependencies(&scoreboard, &branch_tracker, nullptr);

    auto step = [&]() {
        scoreboard.seed_next();
        scheduler.evaluate();
        scheduler.commit();
        // Apply the scheduler's staged buffer pop via the per-warp
        // instr_buffer.commit() (bypass-tick() fixture pattern).
        warps[0].instr_buffer.commit();
    };

    // The warm-up ELIG cycle judges the single buffered entry; its SELECT
    // reads the reset verdict rank and reports BUFFER_EMPTY, so the starvation
    // proper is measured as a delta from here (spec sec 4.3's three-rank issue
    // stage).
    step();
    REQUIRE_FALSE(scheduler.current_output().has_value());
    REQUIRE(stats.total_instructions_issued == 0);
    const uint64_t starved_before = stats.warp_stall_buffer_empty[0];

    // The SELECT picks the one entry; its ACT reaches the face a cycle later.
    step();
    REQUIRE(stats.total_instructions_issued == 1);
    REQUIRE(scheduler.current_diagnostics()[0] == SchedulerIssueOutcome::ISSUED);
    REQUIRE_FALSE(scheduler.current_output().has_value());

    // The very next SELECT starves — one issue is all a depth-1 buffer holds —
    // while the face carries that pick's ACT.
    step();
    REQUIRE(scheduler.current_output().has_value());
    REQUIRE(stats.total_instructions_issued == 1);
    REQUIRE(scheduler.current_diagnostics()[0] == SchedulerIssueOutcome::BUFFER_EMPTY);
    REQUIRE(stats.warp_stall_buffer_empty[0] == starved_before + 1);

    // And nothing follows it onto the face.
    step();
    REQUIRE_FALSE(scheduler.current_output().has_value());
    REQUIRE(stats.total_instructions_issued == 1);
}

// NOTE: under the fault-registration contract (spec §4.8, contract §1) EBREAK
// carries no decode-stage role: it is enrolled into the instruction buffer
// like any instruction and registers a fault only at ISSUE, behind the
// scheduler's branch-shadow gate. Generic pending/backpressure behavior is
// covered by the "DecodeStage: redirect drops carried-forward pending decode"
// and buffer-full backpressure tests above; wrong-path / issue-time EBREAK
// panic coverage belongs to the panic test suite.

namespace {

// A minimal writeback-stall driver (spec sec 4.7): an LDST-typed source and a
// fixed-latency source presenting on the same cycle raise the stall equation,
// which the arbiter REGISTERS -- the freeze lands on the FOLLOWING cycle.
struct LdstFreezeDriver {
    Scoreboard scoreboard;
    WritebackArbiter arbiter;
    QueuedWritebackSource load_src{ExecUnit::LDST};
    QueuedWritebackSource fixed_src{ExecUnit::ALU};

    explicit LdstFreezeDriver(Stats& stats) : arbiter(scoreboard, stats) {
        // Registration order is the arbiter's LDST tie-break: the load is
        // the port winner and the fixed unit the preempted loser.
        arbiter.add_source(&load_src);
        arbiter.add_source(&fixed_src);
    }

    // Arm a collision for THIS cycle's arbiter.evaluate(); the resulting
    // freeze is observed by every consumer on the NEXT cycle.
    void arm(bool collide) {
        if (!collide) return;
        if (fixed_src.queue_depth() == 0) {
            WritebackEntry fixed;
            fixed.valid = true;
            fixed.dest_reg = 0;
            fixed.source_unit = ExecUnit::ALU;
            fixed_src.enqueue(fixed);
        }
        WritebackEntry load;
        load.valid = true;
        load.dest_reg = 0;
        load.source_unit = ExecUnit::LDST;
        load_src.enqueue(load);
    }
};

}  // namespace

TEST_CASE("LdStUnit: a presentation held across a writeback freeze is consumed "
          "once, and the walk, the push and the push count advance on frozen "
          "cycles",
          "[timing][contention][ldst]") {
    // Spec sec 4.7: the LDST unit's entire share of the freeze is the dispatch
    // shim's consume-once gate. The operand collector's face holds under the
    // registered stall, so a presentation spans several cycles and must be
    // taken exactly once -- on the last cycle of the hold, when the stall is
    // low. Everything past the shim (the address walk, the FIFO push, the
    // push counter) is outside the freeze domain and runs on frozen cycles.
    Stats stats;
    LdstFreezeDriver drv(stats);
    OperandCollector opcoll(stats);
    opcoll.set_writeback_arbiter(&drv.arbiter);  // its face holds when frozen
    // 8 AGUs over WARP_SIZE lanes: BEATS = 4, so the walk spans four select
    // cycles, the drain runs in its own rank on the fifth, and the entry
    // reaches the FIFO on the sixth.
    LdStUnit ldst(8, 4, stats);
    RegFifo<AddrGenFIFOEntry> addr_gen_fifo;
    ldst.set_addr_gen_fifo(&addr_gen_fifo);
    ldst.set_operand_collector(&opcoll);
    ldst.set_writeback_arbiter(&drv.arbiter);

    auto issue = make_issue_output(LW(5, 0, 0));
    issue.trace.is_load = true;

    // One cycle in TimingModel's order: the arbiter computes (and registers)
    // its verdict first; the consumers read last cycle's committed verdict.
    // current_writeback_stalled() read AFTER a cycle is therefore the level
    // the NEXT cycle consumes as its freeze.
    auto cycle = [&](bool collide, bool do_accept) {
        drv.arm(collide);
        drv.arbiter.evaluate();
        opcoll.seed_next();
        ldst.seed_next();
        if (do_accept) opcoll.accept(issue);
        ldst.evaluate();   // reads opcoll's COMMITTED output
        opcoll.evaluate();
        ldst.commit();
        opcoll.commit();
        addr_gen_fifo.commit();
        drv.arbiter.commit();
    };

    // Cycle 0: the LDST op lands on the operand collector's face; a collision
    // is armed, so cycle 1 is frozen.
    cycle(/*collide=*/true, /*do_accept=*/true);
    REQUIRE(drv.arbiter.current_writeback_stalled());  // cycle 1 is frozen
    REQUIRE(opcoll.current_output().has_value());
    REQUIRE_FALSE(ldst.current_busy());

    // Cycles 1 and 2 are frozen: the face holds and the shim does NOT take.
    // An ungated accept here would restart the walk on every held cycle.
    cycle(/*collide=*/true, /*do_accept=*/false);
    REQUIRE(drv.arbiter.current_writeback_stalled());  // cycle 2 is frozen
    REQUIRE(opcoll.current_output().has_value());
    REQUIRE_FALSE(ldst.current_busy());
    cycle(/*collide=*/false, /*do_accept=*/false);
    REQUIRE_FALSE(drv.arbiter.current_writeback_stalled());  // cycle 3 runs
    REQUIRE(opcoll.current_output().has_value());
    REQUIRE_FALSE(ldst.current_busy());

    // Cycle 3 is the last cycle of the hold (stall low): the take fires, the
    // face advances, and the walk's first beat select rides this cycle. A
    // collision armed here freezes cycle 4, the walk's second select.
    cycle(/*collide=*/true, /*do_accept=*/false);
    REQUIRE(drv.arbiter.current_writeback_stalled());  // cycle 4 is frozen
    REQUIRE_FALSE(opcoll.current_output().has_value());
    REQUIRE(ldst.current_busy());
    REQUIRE(ldst.current_cycles_remaining() == 3u);
    REQUIRE(stats.ldst_stats.instructions == 1u);

    // Cycles 4 and 5 (both frozen): the beat selects advance anyway -- a unit
    // that froze its walk would show the same countdown on each of them.
    cycle(/*collide=*/true, /*do_accept=*/false);
    REQUIRE(drv.arbiter.current_writeback_stalled());  // cycle 5 is frozen
    REQUIRE(ldst.current_busy());
    REQUIRE(ldst.current_cycles_remaining() == 2u);
    cycle(/*collide=*/true, /*do_accept=*/false);
    REQUIRE(drv.arbiter.current_writeback_stalled());  // cycle 6 is frozen
    REQUIRE(ldst.current_busy());
    REQUIRE(ldst.current_cycles_remaining() == 1u);

    // Cycle 6 (frozen): the last beat select hands the entry to the drain rank
    // and frees the select rank. Another collision freezes cycle 7.
    cycle(/*collide=*/true, /*do_accept=*/false);
    REQUIRE(drv.arbiter.current_writeback_stalled());  // cycle 7 is frozen
    REQUIRE_FALSE(ldst.current_busy());
    REQUIRE(ldst.current_push_pending());
    REQUIRE(ldst.current_fifo_empty());

    // Cycle 7 (frozen): the drain completes and the entry stands on the push
    // face. Another collision freezes cycle 8, the push cycle.
    cycle(/*collide=*/true, /*do_accept=*/false);
    REQUIRE(drv.arbiter.current_writeback_stalled());  // cycle 8 is frozen
    REQUIRE(ldst.current_push_pending());
    REQUIRE(ldst.current_fifo_empty());

    // Cycle 8 (frozen): the push lands and the global push count follows it.
    cycle(/*collide=*/false, /*do_accept=*/false);
    REQUIRE_FALSE(drv.arbiter.current_writeback_stalled());  // cycle 9 runs
    REQUIRE_FALSE(ldst.current_fifo_empty());
    REQUIRE(ldst.current_fifo_total_pushes() == 1u);
    REQUIRE_FALSE(ldst.current_push_pending());

    // Nothing was taken twice: one instruction, one entry, one push.
    cycle(/*collide=*/false, /*do_accept=*/false);
    REQUIRE(stats.ldst_stats.instructions == 1u);
    REQUIRE(addr_gen_fifo.current_size() == 1u);
    REQUIRE(ldst.current_fifo_total_pushes() == 1u);
}

TEST_CASE("LdStUnit: a shared-memory push does not advance the global push "
          "count",
          "[timing][ldst]") {
    // Spec sec 4.3: the global path's in-transit term is (issued to the
    // global path - GLOBAL pushes). A shared push counted here would let the
    // scheduler admit one global entry too many.
    Stats stats;
    LdStUnit ldst(32, 4, 4, stats);
    RegFifo<AddrGenFIFOEntry> addr_gen_fifo;
    RegFifo<AddrGenFIFOEntry> shared_fifo;
    ldst.set_addr_gen_fifo(&addr_gen_fifo);
    ldst.set_shared_mem_fifo(&shared_fifo);

    auto shld = make_issue_output(
        i_type(0, 0, isa::FUNCT3_SHW, 6, isa::OP_SHLD));
    shld.trace.is_shared_load = true;
    auto lw = make_issue_output(LW(5, 0, 0));
    lw.trace.is_load = true;

    auto step = [&]() {
        ldst.evaluate();
        ldst.commit();
        addr_gen_fifo.commit();
        shared_fifo.commit();
    };

    ldst.accept(DispatchInput{shld.decoded, shld.trace, shld.warp_id, shld.pc}, 1);
    step();
    step();
    step();
    REQUIRE(shared_fifo.current_size() == 1u);
    REQUIRE(ldst.current_fifo_total_pushes() == 0u);

    ldst.accept(DispatchInput{lw.decoded, lw.trace, lw.warp_id, lw.pc}, 4);
    step();
    step();
    step();
    REQUIRE(addr_gen_fifo.current_size() == 1u);
    REQUIRE(ldst.current_fifo_total_pushes() == 1u);
}

