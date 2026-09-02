// Directed timing claims of the three-rank issue stage (spec §4.3, with the
// front-end anchors of §4.2, the writeback offsets of §4.7 and the scoreboard
// rules of §8):
//
//   1. The issue latency: a candidate judged by the ELIG rank at evaluation
//      E is picked at E+1 (SELECT) and stands on the issue face at E+3 (ACT
//      at E+2 -- `current_act_output()`, then `current_output()`); the unit
//      accepts it at E+4, where `WritebackEntry::issue_cycle` is stamped.
//      For a clean warp E = 4, so the first face is at 7 and the first
//      stamped issue_cycle is 8.
//   2. A RAW dependent is released by the writeback arbiter's REGISTERED
//      commit: the grant at G clears the scoreboard so that `current_pending`
//      reads false from G+2, the dependent's ELIG is G+2 and its pick G+3.
//      ALU producer at ELIG T (consumed at T+8): dependent ELIG T+10, and the
//      two stamped issue_cycles are 10 apart -- one more than a same-cycle
//      clear would allow.
//   3. The FIFO occupancy margin on every FIFO-gated path (global address
//      generation, shared memory, tensor, copy): a candidate is refused when
//      population + margin > depth, where margin is 1 if the pick taken
//      beside the judgement popped the candidate's own warp or took the same
//      path, and 2 otherwise.
//   4. TWAIT reads its counter as a committed value: a counter that reaches
//      the threshold at committed cycle C is admitted by the ELIG at C and
//      the TWAIT is picked (issue-consumed) at C+1.
//   5. The divide busy wire is a committed read: a DIV candidate is refused
//      by every evaluation that reads busy true and admitted by the first
//      that reads it false, picked the cycle after.
//   6. The round-robin pointers (fetch and issue) walk the PHYSICAL warp
//      count (8) and start at SimConfig::rr_launch_phase: the scan at tick c
//      starts from warp (phase + c - 1) mod 8.

#include "catch.hpp"

#include "gpu_sim/config.h"
#include "gpu_sim/decoder.h"
#include "gpu_sim/functional/functional_model.h"
#include "gpu_sim/isa.h"
#include "gpu_sim/stats.h"
#include "gpu_sim/timing/branch_shadow_tracker.h"
#include "gpu_sim/timing/divide_unit.h"
#include "gpu_sim/timing/ldst_unit.h"
#include "gpu_sim/timing/operand_collector.h"
#include "gpu_sim/timing/scoreboard.h"
#include "gpu_sim/timing/tensor_unit.h"
#include "gpu_sim/timing/timing_model.h"
#include "gpu_sim/timing/timing_trace.h"
#include "gpu_sim/timing/warp_scheduler.h"
#include "rv32_encode.h"

#include <cstdint>
#include <cstdio>
#include <fstream>
#include <memory>
#include <optional>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

using namespace gpu_sim;

namespace {

// ---- encoders for the custom opcodes ---------------------------------------

// TMMA.LO rs1(a_base), rd_field(b_base), imm12(row).
uint32_t encode_tmma_lo(uint32_t rs1, uint32_t b_base_field, int32_t tmem_row) {
    return i_type(tmem_row, rs1, isa::FUNCT3_TMMA_LO, b_base_field, isa::OP_TENSOR);
}
// TWAIT (full drain: threshold 0).
uint32_t encode_twait() {
    return i_type(0, 0, isa::FUNCT3_TWAIT, 0, isa::OP_TENSOR);
}
// SHLD rd, imm(rs1) -- the shared-memory word load.
uint32_t encode_shld(uint32_t rd, uint32_t rs1, int32_t imm) {
    return i_type(imm, rs1, isa::FUNCT3_SHW, rd, isa::OP_SHLD);
}

// ---- a bare scheduler fixture ---------------------------------------------
// Seed / evaluate / commit / apply the staged pops / commit the scoreboard, in
// TimingModel::tick()'s order. The three ranks map onto steps: an entry pushed
// before step 1 is judged at step 1, picked at step 2 (`current_act_output()`,
// the issue count, the buffer pop, the scoreboard set), published at step 3
// (`current_output()`). Refusals are counted at the SELECT step.
struct SchedulerFixture {
    SimConfig config;
    FunctionalModel func_model;
    Stats stats;
    Scoreboard scoreboard;
    BranchShadowTracker branch_tracker;
    std::vector<WarpState> warps;
    std::unique_ptr<WarpScheduler> scheduler;

    explicit SchedulerFixture(uint32_t num_warps, uint32_t buffer_depth = 3)
        : config(), func_model(config) {
        config.num_warps = num_warps;
        config.start_pc = 0;
        func_model = FunctionalModel(config);
        for (uint32_t w = 0; w < num_warps; ++w) {
            warps.emplace_back(buffer_depth);
            warps.back().reset(0);
        }
        scheduler = std::make_unique<WarpScheduler>(
            num_warps, warps.data(), func_model, stats,
            config.multiply_pipeline_stages);
        scheduler->set_dependencies(&scoreboard, &branch_tracker, nullptr);
    }

    void push(uint32_t warp, uint32_t pc, uint32_t raw) {
        func_model.instruction_memory().write(pc / 4, raw);
        BufferEntry entry;
        entry.decoded = Decoder::decode(raw);
        entry.warp_id = warp;
        entry.pc = pc;
        warps[warp].instr_buffer.push(entry);
    }

    void step() {
        scoreboard.seed_next();
        scheduler->evaluate();
        scheduler->commit();
        for (auto& w : warps) w.instr_buffer.commit();
        scoreboard.commit();
    }

    // The warp picked at this step, if any (the SELECT->ACT rank).
    std::optional<uint32_t> picked_warp() const {
        const auto& act = scheduler->current_act_output();
        if (!act.has_value()) return std::nullopt;
        return act->warp_id;
    }
};

// ---- a recording full-pipeline run -----------------------------------------
struct WbRec {
    uint32_t warp_id = 0;
    uint32_t dest_reg = 0;
    uint64_t issue_cycle = 0;  // stamped at unit accept (evaluation + 4)
};

struct PipeRun {
    SimConfig config;
    FunctionalModel model;
    Stats stats;
    std::vector<WbRec> wbs;

    explicit PipeRun(uint32_t num_warps) : config(), model(config) {
        config.num_warps = num_warps;
        config.start_pc = 0;
        config.instruction_buffer_depth = 3;
        config.external_memory_latency_cycles = 17;
    }

    void run(const std::vector<uint32_t>& prog, uint64_t max_cycles = 5000) {
        model = FunctionalModel(config);
        for (size_t i = 0; i < prog.size(); ++i)
            model.instruction_memory().write(static_cast<uint32_t>(i), prog[i]);
        model.init_kernel(config);
        TimingModel timing(config, model, stats);
        std::optional<std::pair<uint32_t, uint64_t>> last_key;
        for (uint64_t i = 0; i < max_cycles; ++i) {
            const bool keep = timing.tick();
            const auto& wb = timing.current_committed_writeback();
            if (wb.has_value()) {
                std::pair<uint32_t, uint64_t> key{wb->warp_id, wb->issue_cycle};
                if (!last_key.has_value() || *last_key != key) {
                    wbs.push_back(WbRec{wb->warp_id, wb->dest_reg, wb->issue_cycle});
                    last_key = key;
                }
            }
            if (!keep) break;
        }
    }

    const WbRec* first(uint32_t warp, uint32_t dest) const {
        for (const auto& r : wbs)
            if (r.warp_id == warp && r.dest_reg == dest) return &r;
        return nullptr;
    }
};

// Fetch-ahead padding past a terminating ECALL (fetch runs ahead of issue by
// the buffer depth; the padding keeps those speculative words decodable).
void pad_after_ecall(std::vector<uint32_t>& prog) {
    for (int i = 0; i < 6; ++i) prog.push_back(ADDI(5, 5, 1));
}

// The (cycle, warp) of every ISSUE record of a full run with the ISSUE
// boundary capture on: the issue face, as the operand collector latches it.
std::vector<std::pair<uint64_t, uint32_t>> issue_faces(
    const SimConfig& config_in, const std::vector<uint32_t>& prog,
    const std::string& path) {
    std::remove(path.c_str());
    SimConfig config = config_in;
    FunctionalModel model(config);
    for (size_t i = 0; i < prog.size(); ++i)
        model.instruction_memory().write(static_cast<uint32_t>(i), prog[i]);
    model.init_kernel(config);
    Stats stats;
    TimingTraceOptions trace_options;
    trace_options.issue_boundary_path = path;
    {
        TimingModel timing(config, model, stats, trace_options);
        for (uint64_t c = 0; c < 5000; ++c) {
            if (!timing.tick()) break;
        }
    }
    std::vector<std::pair<uint64_t, uint32_t>> faces;
    std::ifstream in(path);
    std::string line;
    while (std::getline(in, line)) {
        std::istringstream fields(line);
        std::string kind;
        uint64_t cycle = 0;
        uint32_t warp = 0;
        if ((fields >> kind >> cycle >> warp) && kind == "ISSUE") {
            faces.emplace_back(cycle, warp);
        }
    }
    std::remove(path.c_str());
    return faces;
}

}  // namespace

// ===========================================================================
// 1. The issue latency.
// ===========================================================================

TEST_CASE("Issue ranks: a candidate is picked one step after its judgement and "
          "faces two steps after the pick",
          "[scheduler][issue_ranks]") {
    SchedulerFixture f(1);
    f.push(0, 0, ADDI(5, 0, 1));

    f.step();  // ELIG
    REQUIRE_FALSE(f.picked_warp().has_value());
    REQUIRE_FALSE(f.scheduler->current_output().has_value());
    REQUIRE(f.stats.total_instructions_issued == 0);
    REQUIRE_FALSE(f.warps[0].instr_buffer.is_empty());

    f.step();  // SELECT
    REQUIRE(f.picked_warp() == 0u);
    REQUIRE_FALSE(f.scheduler->current_output().has_value());
    REQUIRE(f.stats.total_instructions_issued == 1);
    REQUIRE(f.warps[0].instr_buffer.is_empty());
    REQUIRE(f.scoreboard.current_pending(0, 5));

    f.step();  // ACT
    REQUIRE_FALSE(f.picked_warp().has_value());
    REQUIRE(f.scheduler->current_output().has_value());
    REQUIRE(f.scheduler->current_output()->pc == 0);

    f.step();  // the face presents nothing when no pick preceded it
    REQUIRE_FALSE(f.scheduler->current_output().has_value());
}

TEST_CASE("Issue ranks: a clean warp's first op is on the face at cycle 7 and "
          "accepted at cycle 8",
          "[scheduler][issue_ranks][pipeline]") {
    // Spec §4.2/§4.3: fetch at 1, decode rank at 3, buffer at 4 -> ELIG 4,
    // SELECT 5, ACT 6, face 7, unit accept 8 (the issue_cycle stamp).
    PipeRun run(1);
    std::vector<uint32_t> prog = {ADDI(5, 0, 1), ECALL()};
    pad_after_ecall(prog);
    run.run(prog);
    const WbRec* first = run.first(0, 5);
    REQUIRE(first != nullptr);
    REQUIRE(first->issue_cycle == 8);
}

// ===========================================================================
// 2. The RAW dependent behind the arbiter's registered commit.
// ===========================================================================

TEST_CASE("Issue ranks: an ALU->ALU RAW dependent is accepted ten cycles after "
          "its producer",
          "[scheduler][issue_ranks][scoreboard][pipeline]") {
    // Producer ELIG T, arbiter consume T+8 (spec §4.7); the grant registers
    // into the arbiter's committed entry and the clear is staged from it one
    // cycle later, so the dependent's ELIG is T+10 (spec §8), its pick T+11
    // and its unit accept T+14 -- ten after the producer's T+4. A clear
    // applied on the grant cycle itself would admit the dependent at T+9 and
    // read 9 here.
    PipeRun run(1);
    std::vector<uint32_t> prog = {ADDI(5, 0, 1), ADDI(6, 5, 1), ECALL()};
    pad_after_ecall(prog);
    run.run(prog);
    const WbRec* producer = run.first(0, 5);
    const WbRec* dependent = run.first(0, 6);
    REQUIRE(producer != nullptr);
    REQUIRE(dependent != nullptr);
    REQUIRE(producer->issue_cycle == 8);
    REQUIRE(dependent->issue_cycle - producer->issue_cycle == 10);
}

// ===========================================================================
// 3. The occupancy margin.
// ===========================================================================

namespace {

// One FIFO-gated path under test: how to encode its op, its instruction
// type and the stall counter its gate credits.
struct PathUnderTest {
    const char* name;
    uint32_t (*encode)(uint32_t rd);
    InstructionType type;
    const uint64_t Stats::*stall_counter;
};

uint32_t encode_global_load(uint32_t rd) { return LW(rd, 0, 0); }
uint32_t encode_shared_load(uint32_t rd) { return encode_shld(rd, 0, 0); }
uint32_t encode_tensor_op(uint32_t rd) {
    return encode_tmma_lo(/*rs1=*/0, /*b_base=*/0, static_cast<int32_t>(rd));
}

// Wire a depth-3 FIFO for every gated path. Nothing drains in this fixture
// (no operand collector), so every issued op stays in transit for the rest
// of the test. At 32 AGUs the addr-gen accept cadence is one cycle, so no
// LDST spacing countdown is armed.
struct GatedPaths {
    LdStUnit ldst;
    TensorUnit tensor;
    explicit GatedPaths(SchedulerFixture& f)
        : ldst(/*num_ldst_units=*/32, /*fifo_depth=*/3, /*shared_fifo_depth=*/3,
               f.stats),
          tensor(/*array_dim=*/16, /*fifo_depth=*/3, f.stats, /*num_banks=*/32) {
        f.scheduler->set_dependencies(&f.scoreboard, &f.branch_tracker, &ldst);
        f.scheduler->set_tensor_unit(&tensor);
    }
};

const PathUnderTest kPaths[] = {
    {"global", encode_global_load, InstructionType::LOAD,
     &Stats::scheduler_ldst_fifo_full_stall_cycles},
    {"shared", encode_shared_load, InstructionType::SHARED_LOAD,
     &Stats::scheduler_ldst_fifo_full_stall_cycles},
    {"tensor", encode_tensor_op, InstructionType::TMMA,
     &Stats::tensor_fifo_full_stall_cycles},
};

}  // namespace

TEST_CASE("Issue ranks: the occupancy margin is one beside the candidate's own "
          "warp's pick and two otherwise",
          "[scheduler][issue_ranks][ldst][tensor]") {
    for (const PathUnderTest& path : kPaths) {
        SECTION(std::string(path.name) + ": three ops streamed from one warp all "
                "issue at depth 3") {
            // Each judgement sits beside the pick of the candidate's own
            // warp: population 0 + 2 <= 3, then 1 + 1 <= 3, then 2 + 1 <= 3.
            SchedulerFixture f(1);
            GatedPaths paths(f);
            f.push(0, 0, path.encode(5));
            f.push(0, 4, path.encode(6));
            f.push(0, 8, path.encode(7));
            for (int k = 0; k < 6; ++k) f.step();
            REQUIRE(f.stats.total_instructions_issued == 3);
            REQUIRE(f.stats.*path.stall_counter == 0);
        }
        SECTION(std::string(path.name) + ": the third op judged beside no pick "
                "is refused at the same population") {
            // Two ops in transit; the third arrives on an idle cycle, so its
            // judgement carries margin 2: 2 + 2 > 3.
            SchedulerFixture f(1);
            GatedPaths paths(f);
            f.push(0, 0, path.encode(5));
            f.push(0, 4, path.encode(6));
            for (int k = 0; k < 4; ++k) f.step();  // both picked, face drained
            REQUIRE(f.stats.total_instructions_issued == 2);
            f.push(0, 8, path.encode(7));
            f.step();  // judged beside no pick: refused
            f.step();  // the refusal is counted
            REQUIRE(f.stats.total_instructions_issued == 2);
            REQUIRE(f.stats.*path.stall_counter == 1);
            for (int k = 0; k < 4; ++k) f.step();
            REQUIRE(f.stats.total_instructions_issued == 2);
            REQUIRE(f.stats.*path.stall_counter == 5);
            REQUIRE_FALSE(f.scheduler->current_output().has_value());
        }
        SECTION(std::string(path.name) + ": another warp's op judged beside a "
                "pick that took the same path is admitted at that population") {
            // Warp 0's second op is picked at step 3; warp 1's op, judged in
            // that same evaluate, sees the pick take its path and carries
            // margin 1: 2 + 1 <= 3. Judged one cycle later it would carry 2
            // and be refused (the section above).
            SchedulerFixture f(2);
            GatedPaths paths(f);
            f.push(0, 0, path.encode(5));
            f.push(0, 4, path.encode(6));
            f.step();  // ELIG: warp 0's first op
            f.step();  // SELECT picks it; ELIG judges warp 0's second
            f.push(1, 0, path.encode(7));
            f.step();  // SELECT picks warp 0's second; ELIG admits warp 1's op
            f.step();  // SELECT picks warp 1's op
            REQUIRE(f.picked_warp() == 1u);
            REQUIRE(f.stats.total_instructions_issued == 3);
            REQUIRE(f.stats.*path.stall_counter == 0);
        }
    }
}

// ===========================================================================
// 4. The TWAIT stale release.
// ===========================================================================

TEST_CASE("Issue ranks: a TWAIT whose counter clears at committed cycle C is "
          "picked at C+1",
          "[scheduler][issue_ranks][tensor]") {
    SchedulerFixture f(1);
    f.scoreboard.seed_next();
    f.scoreboard.increment_outstanding_tensor(0);
    f.scoreboard.commit();
    f.push(0, 0, encode_twait());

    f.step();  // ELIG: counter 1 > threshold 0 -> AT_TWAIT
    f.step();  // SELECT counts the hold
    REQUIRE(f.stats.twait_stall_cycles == 1);
    REQUIRE(f.stats.total_instructions_issued == 0);

    // The completion decrements the counter; it is committed before the next
    // evaluate (cycle C's committed plane).
    f.scoreboard.seed_next();
    f.scoreboard.decrement_outstanding_tensor(0);
    f.scoreboard.commit();

    f.step();  // C: ELIG admits; SELECT still consumes the stale AT_TWAIT verdict
    REQUIRE(f.stats.total_instructions_issued == 0);
    REQUIRE(f.stats.twait_stall_cycles == 2);
    REQUIRE_FALSE(f.warps[0].instr_buffer.is_empty());

    f.step();  // C+1: the TWAIT is picked and issue-consumed
    REQUIRE(f.stats.total_instructions_issued == 1);
    REQUIRE(f.stats.twait_stall_cycles == 2);
    REQUIRE(f.warps[0].instr_buffer.is_empty());
    REQUIRE_FALSE(f.picked_warp().has_value());  // no face record follows
}

// ===========================================================================
// 5. The divide busy-fall staleness.
// ===========================================================================

TEST_CASE("Issue ranks: a DIV is refused by every evaluation that reads busy "
          "true and picked one cycle after the first that reads it false",
          "[scheduler][issue_ranks][divide]") {
    SchedulerFixture f(1);
    DivideUnit div(f.stats);
    f.scheduler->set_divide_unit(&div);

    // Occupy the divide unit: a divide run to completion with its result left
    // buffered in the completion slot is FULL-occupancy busy (spec §4.6).
    DispatchInput in;
    in.decoded.muldiv_op = MulDivOp::DIVU;
    in.decoded.target_unit = ExecUnit::DIVIDE;
    in.decoded.rd = 9;
    in.decoded.has_rd = true;
    in.warp_id = 0;
    in.trace.warp_id = 0;
    for (uint32_t lane = 0; lane < WARP_SIZE; ++lane) in.trace.div_dividend[lane] = 0;
    div.accept(in, 0);
    div.commit();
    for (uint32_t k = 0; k < kDivideLaneGroups * 3 + 3; ++k) {
        div.seed_next();
        div.evaluate();
        div.commit();
    }
    REQUIRE(div.current_has_result());
    REQUIRE(div.current_busy());

    f.push(0, 0, DIV(5, 0, 0));
    f.step();  // ELIG reads busy true: refused
    f.step();  // counted
    REQUIRE(f.stats.total_instructions_issued == 0);
    REQUIRE(f.scheduler->current_diagnostics()[0] ==
            SchedulerIssueOutcome::UNIT_BUSY_DIVIDE);
    REQUIRE(f.stats.scheduler_unit_busy_stall_cycles[
                exec_unit_index(ExecUnit::DIVIDE)] == 1);

    // The result drains through the port: busy falls, visible from this
    // cycle F on.
    div.seed_next();
    div.evaluate();
    div.consume_result();
    div.commit();
    REQUIRE_FALSE(div.current_busy());

    f.step();  // F: the ELIG reads busy false and admits; the stale refusal is counted
    REQUIRE(f.stats.total_instructions_issued == 0);
    REQUIRE(f.stats.scheduler_unit_busy_stall_cycles[
                exec_unit_index(ExecUnit::DIVIDE)] == 2);
    f.step();  // F+1: picked
    REQUIRE(f.picked_warp() == 0u);
    REQUIRE(f.stats.total_instructions_issued == 1);
    REQUIRE(f.scheduler->current_diagnostics()[0] == SchedulerIssueOutcome::ISSUED);
    REQUIRE(f.stats.scheduler_unit_busy_stall_cycles[
                exec_unit_index(ExecUnit::DIVIDE)] == 2);
}

// ===========================================================================
// 6. The round-robin launch phase.
// ===========================================================================

TEST_CASE("Issue ranks: the fetch scan walks the physical warp count from the "
          "launch phase",
          "[scheduler][issue_ranks][fetch][pipeline]") {
    SECTION("phase 5, two warps: the first faces are warps 0, 0, 0, 1") {
        // Fetch at tick c scans from (5 + c - 1) mod 8: ticks 1..3 start at
        // warps 5, 6, 7 and wrap to warp 0 each time; tick 4 starts at warp
        // 0, but warp 0 has its three words in flight (the §4.2 depth-3
        // gate), so warp 1 is fetched. The faces follow at 7, 8, 9, 10.
        SimConfig config;
        config.num_warps = 2;
        config.start_pc = 0;
        config.instruction_buffer_depth = 3;
        config.rr_launch_phase = 5;
        std::vector<uint32_t> prog = {ADDI(5, 0, 1), ADDI(6, 0, 2), ADDI(7, 0, 3),
                                      ADDI(8, 0, 4), ECALL()};
        pad_after_ecall(prog);
        const auto faces = issue_faces(config, prog, "issue_ranks_phase5.trace");
        REQUIRE(faces.size() >= 4);
        const std::vector<std::pair<uint64_t, uint32_t>> expected = {
            {7, 0}, {8, 0}, {9, 0}, {10, 1}};
        for (size_t i = 0; i < expected.size(); ++i) {
            CAPTURE(i);
            REQUIRE(faces[i] == expected[i]);
        }
    }
    SECTION("phase 4, eight warps: the first faces are warps 4, 5, 6, 7, 0, 1, 2, 3") {
        // One fetch per tick from warp (4 + c - 1) mod 8, each word on the
        // face six cycles after its fetch.
        SimConfig config;
        config.num_warps = 8;
        config.start_pc = 0;
        config.instruction_buffer_depth = 3;
        config.rr_launch_phase = 4;
        std::vector<uint32_t> prog = {ADDI(5, 0, 1), ADDI(6, 0, 2), ECALL()};
        pad_after_ecall(prog);
        const auto faces = issue_faces(config, prog, "issue_ranks_phase4.trace");
        REQUIRE(faces.size() >= 8);
        const uint32_t expected_warps[8] = {4, 5, 6, 7, 0, 1, 2, 3};
        for (size_t i = 0; i < 8; ++i) {
            CAPTURE(i);
            REQUIRE(faces[i].first == 7 + i);
            REQUIRE(faces[i].second == expected_warps[i]);
        }
    }
}

TEST_CASE("Issue ranks: set_rr_launch_phase seeds the scheduler's pointer so the "
          "SELECT at tick c scans from (phase + c - 1) mod 8",
          "[scheduler][issue_ranks]") {
    // Eight ready warps, one op each: the picks from step 2 on follow the
    // pointer, which advances once per evaluate and starts at the phase.
    struct Case { uint32_t phase; uint32_t first_pick; };
    for (const Case c : {Case{0, 1}, Case{4, 5}}) {
        SECTION("phase " + std::to_string(c.phase)) {
            SchedulerFixture f(8);
            f.scheduler->set_rr_launch_phase(c.phase);
            for (uint32_t w = 0; w < 8; ++w) f.push(w, 0, ADDI(5, 0, 1));
            f.step();  // ELIG judges all eight
            for (uint32_t k = 0; k < 8; ++k) {
                f.step();  // SELECT at tick k + 2
                CAPTURE(k);
                REQUIRE(f.picked_warp() == (c.first_pick + k) % MAX_WARPS);
            }
        }
    }
}
