// Targeted timing claims of the registered front end and the per-warp
// reconvergence-stack walk (spec §4.2, §2.6):
//
//   1. The decode rank: a word standing in the fetch register during cycle N
//      is in its buffer at N+2, not N+1.
//   2. A buffer slot's five-cycle refill loop (fetch -> buffer at +3, the
//      pick and its pop at +4, the freed slot visible to the capacity gate at
//      +5) caps a lone streaming warp at depth/5 words per cycle: three issues
//      in every five at depth 3, four in every five at depth 4, one per cycle
//      from depth 5 up.
//   3. Sequential prefetch with squash: a taken JAL on a lone warp costs two
//      dead fetch slots while the buffer has room, fewer once the capacity
//      gate takes them back, and fewer again when other warps are eligible to
//      spend them.
//   4. A merge-then-switch through a spent run of N >= 2 charges N cycles
//      more than a plain switch (the walk, then the registered slot); a run
//      of 1 is a plain switch.
//   5. Walks are per warp: a second multi-merge resolving during another
//      warp's walk is charged its own full run, and a walk's switch redirect
//      waits for the redirect channel behind the ALU's own resolve.
//
// The registered redirect's own +1 (spec §4.2 misprediction step 1) is pinned
// at stage level in test_timing_components.cpp ("redirect flushes buffered
// state") and end to end by the reference traces (B2/B4/F1/F3/F5).

#include "catch.hpp"

#include "gpu_sim/config.h"
#include "gpu_sim/decoder.h"
#include "gpu_sim/functional/functional_model.h"
#include "gpu_sim/isa.h"
#include "gpu_sim/stats.h"
#include "gpu_sim/timing/alu_unit.h"
#include "gpu_sim/timing/branch_predictor.h"
#include "gpu_sim/timing/branch_shadow_tracker.h"
#include "gpu_sim/timing/decode_stage.h"
#include "gpu_sim/timing/fetch_stage.h"
#include "gpu_sim/timing/timing_model.h"
#include "rv32_encode.h"

#include <array>
#include <cstdint>
#include <memory>
#include <optional>
#include <vector>

using namespace gpu_sim;

namespace {

// ---- a recording full-pipeline run (the reference-trace harness's shape) ---
struct WbRec {
    uint32_t warp_id = 0;
    uint32_t dest_reg = 0;
    uint64_t issue_cycle = 0;  // stamped at unit accept (the evaluation + 4)
};

struct PipeRun {
    SimConfig config;
    FunctionalModel model;
    Stats stats;
    std::vector<WbRec> wbs;
    uint64_t total_cycles = 0;

    explicit PipeRun(uint32_t num_warps, uint32_t depth = 3) : config(), model(config) {
        config.num_warps = num_warps;
        config.start_pc = 0;
        config.instruction_buffer_depth = depth;
        config.external_memory_latency_cycles = 17;
        config.shared_mem_banks = 32;
    }

    void run(const std::vector<uint32_t>& prog, uint64_t max_cycles = 20000) {
        model = FunctionalModel(config);
        for (size_t i = 0; i < prog.size(); ++i)
            model.instruction_memory().write(static_cast<uint32_t>(i), prog[i]);
        model.init_kernel(config);
        TimingModel timing(config, model, stats);
        std::optional<std::pair<uint32_t, uint64_t>> last_key;
        for (uint64_t i = 0; i < max_cycles; ++i) {
            const bool keep = timing.tick();
            total_cycles = timing.cycle_count();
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
    uint32_t reg(uint32_t w, uint32_t l, uint32_t r) const {
        return model.register_file().read(w, l, r);
    }
};

// ---- fetch + decode driven in TimingModel::tick()'s frontend order ---------
struct FrontendFixture {
    Stats stats;
    StaticDirectionalBranchPredictor predictor;
    InstructionMemory imem{8192};
    std::vector<WarpState> warps;
    Wire<std::array<bool, MAX_WARPS>> flush_wire;
    std::unique_ptr<FetchStage> fetch;
    std::unique_ptr<DecodeStage> decode;

    FrontendFixture(uint32_t num_warps, uint32_t buffer_depth) {
        for (uint32_t w = 0; w < num_warps; ++w) warps.emplace_back(buffer_depth);
        fetch = std::make_unique<FetchStage>(num_warps, warps.data(), imem, predictor, stats);
        decode = std::make_unique<DecodeStage>(warps.data(), *fetch);
        fetch->set_decode(decode.get());
        fetch->set_instr_buffer_flush_request(&flush_wire);
    }

    void tick() {
        flush_wire.reset();
        for (auto& w : warps) w.seed_next();
        decode->seed_next();
        fetch->evaluate();
        decode->evaluate();
        fetch->commit();
        decode->commit();
        const auto& flush_bits = flush_wire.value();
        for (uint32_t w = 0; w < warps.size(); ++w) {
            warps[w].instr_buffer.commit(flush_bits[w]);
            warps[w].commit();
        }
    }
};

// ---- an ALU driven in isolation with a shadow tracker ----------------------
struct AluFixture {
    Stats stats;
    BranchShadowTracker tracker;
    ALUUnit alu{stats};
    uint64_t tick_count = 0;

    AluFixture() { alu.set_branch_tracker(&tracker); }

    // One cycle in TimingModel::tick()'s order for these two: seed, evaluate,
    // commit the ALU, then flip the tracker.
    void tick() {
        tracker.seed_next();
        alu.seed_next();
        alu.evaluate();
        alu.commit();
        tracker.commit();
        ++tick_count;
    }

    static DispatchInput join(uint32_t warp, DivergenceOutcome outcome, uint32_t drained,
                              uint32_t pc = 0x40, uint32_t next_pc = 0x80) {
        DispatchInput in;
        in.decoded = Decoder::decode(JOIN());
        in.warp_id = warp;
        in.pc = pc;
        in.trace.warp_id = warp;
        in.trace.pc = pc;
        in.trace.decoded = in.decoded;
        in.trace.div_outcome = outcome;
        in.trace.div_next_pc = next_pc;
        in.trace.join_entries_drained = drained;
        return in;
    }

    // A forward conditional branch predicted not-taken that resolves taken:
    // a direction mispredict, redirecting to `target`.
    static DispatchInput mispredicted_branch(uint32_t warp, uint32_t pc, uint32_t target) {
        DispatchInput in;
        in.decoded = Decoder::decode(BEQ(0, 0, static_cast<int32_t>(target - pc)));
        in.warp_id = warp;
        in.pc = pc;
        in.trace.warp_id = warp;
        in.trace.pc = pc;
        in.trace.decoded = in.decoded;
        in.trace.is_branch = true;
        in.trace.branch_taken = true;
        in.trace.branch_target = target;
        in.trace.div_outcome = DivergenceOutcome::UNIFORM_BRANCH;
        in.prediction.predicted_taken = false;
        in.prediction.predicted_target = pc + 4;
        return in;
    }

    // Accepts `in` this tick and runs ticks until the warp's shadow (set
    // here first) reads clear; returns the number of ticks from the accept
    // to the first tick whose commit shows it clear.
    uint64_t ticks_until_shadow_clears(const DispatchInput& in, uint64_t limit = 40) {
        tracker.note_branch_issued(in.warp_id);
        tracker.commit();
        alu.accept(in, tick_count);
        for (uint64_t n = 1; n <= limit; ++n) {
            tick();
            if (!tracker.current_in_flight(in.warp_id)) return n;
        }
        return limit + 1;
    }
};

}  // namespace

// ---------------------------------------------------------------------------
// 1. The decode rank.
// ---------------------------------------------------------------------------
TEST_CASE("Front end: a fetched word reaches its buffer two cycles after it stands "
          "in the fetch register (the decode rank)",
          "[timing][frontend]") {
    FrontendFixture f(1, 3);
    f.warps[0].reset(0);
    f.imem.write(0, ADDI(5, 0, 1));
    f.imem.write(1, ADDI(6, 0, 2));
    f.imem.write(2, ADDI(7, 0, 3));

    // Cycle 1: fetch. Cycle 2: the word stands in the register and loads the
    // rank. Cycle 3: the rank pushes; the buffer holds it from the end of 3.
    f.tick();
    REQUIRE(f.fetch->current_output().has_value());
    REQUIRE(f.fetch->current_output()->pc == 0);
    REQUIRE(f.decode->current_rank_warp() == std::nullopt);
    REQUIRE(f.warps[0].instr_buffer.is_empty());

    f.tick();
    REQUIRE(f.decode->current_rank_warp() == std::optional<uint32_t>(0));
    REQUIRE(f.warps[0].instr_buffer.is_empty());  // a one-stage decode would have pushed here

    f.tick();
    REQUIRE(f.warps[0].instr_buffer.size() == 1);
    REQUIRE(f.warps[0].instr_buffer.front().pc == 0);
}

// ---------------------------------------------------------------------------
// 2. The streaming cap: depth/5 words per cycle for a lone warp.
// ---------------------------------------------------------------------------
TEST_CASE("Front end: a lone streaming warp issues three of every five cycles at "
          "depth 3 and four of every five at depth 4",
          "[timing][frontend]") {
    // 24 independent ADDIs into distinct registers, then ECALL. Every stamped
    // issue_cycle is the unit accept, kIssuePathEdges = 4 registered edges
    // after the evaluation that judged the op (spec §4.3).
    constexpr uint32_t kOps = 24;
    std::vector<uint32_t> prog;
    for (uint32_t i = 0; i < kOps; ++i) prog.push_back(ADDI(5 + i, 0, static_cast<int32_t>(i + 1)));
    prog.push_back(ECALL());

    SECTION("depth 3: three issues in every five cycles") {
        PipeRun r(1, 3);
        r.run(prog);
        // The first instruction is judged at 4 and accepted at 8 (§4.2's
        // anchors: buffer @4, ELIG @4, SELECT @5, ACT @6, face @7, accept @8).
        // A buffer slot's word is fetched at c, reaches the buffer at c+3, is
        // picked and popped at c+4, and the freed slot is visible to the
        // capacity gate at c+5 — a five-cycle refill loop per slot, so three
        // slots sustain three issues in every five cycles and the other two
        // cycles fetch nothing: issue(i) = 8 + i + 2 * floor(i / 3).
        for (uint32_t i = 0; i < kOps; ++i) {
            const WbRec* w = r.first(0, 5 + i);
            REQUIRE(w);
            CAPTURE(i, w->issue_cycle);
            CHECK(w->issue_cycle == 8 + i + 2 * (i / 3));
        }
    }
    SECTION("depth 4: four issues in every five cycles") {
        // One more slot in the same five-cycle loop buys exactly one more
        // issue per five cycles: issue(i) = 8 + i + floor(i / 4). A depth that
        // covers the whole loop (5) would issue every cycle.
        PipeRun r(1, 4);
        r.run(prog);
        for (uint32_t i = 0; i < kOps; ++i) {
            const WbRec* w = r.first(0, 5 + i);
            REQUIRE(w);
            CAPTURE(i, w->issue_cycle);
            CHECK(w->issue_cycle == 8 + i + i / 4);
        }
    }
}

// ---------------------------------------------------------------------------
// 3. Sequential prefetch with squash.
// ---------------------------------------------------------------------------
TEST_CASE("Front end: a taken JAL squashes two sequential-guess fetches on a lone "
          "warp and fewer when other warps fill the slots",
          "[timing][frontend]") {
    // Four JALs, each hopping over one word; every warp runs the same
    // program. Word index: 0 JAL->2, 1 (skipped), 2 JAL->4, 3, 4 JAL->6, 5,
    // 6 JAL->8, 7, 8 ADDI, 9 ECALL.
    std::vector<uint32_t> prog;
    for (int i = 0; i < 4; ++i) {
        prog.push_back(JAL(0, 8));
        prog.push_back(ADDI(20, 0, 99));  // skipped; never executes
    }
    prog.push_back(ADDI(21, 0, 7));
    prog.push_back(ECALL());

    SECTION("one warp, one JAL: the warp is re-picked in both dead cycles") {
        PipeRun r(1);
        r.run({JAL(0, 8), ADDI(20, 0, 99), ADDI(21, 0, 7), ECALL()});
        REQUIRE(r.reg(0, 0, 20) == 0);
        REQUIRE(r.reg(0, 0, 21) == 7);
        // The JAL is fetched @1 and stands @2 (A = 2). The warp is re-picked
        // @2 (its word still arriving; in-flight count 1) and @3 (the arrival
        // being resolved; count 2): both words are dead, and the target is
        // fetched @4 from the corrected PC.
        CHECK(r.stats.fetch_squashed_words == 2);
        CHECK(r.stats.branch_flushes == 0);
    }
    SECTION("one warp, four JALs: the capacity gate takes back the dead slots "
            "once the shadow has filled the buffer") {
        PipeRun r(1);
        r.run(prog);
        REQUIRE(r.reg(0, 0, 20) == 0);
        REQUIRE(r.reg(0, 0, 21) == 7);
        // JAL0 (fetched @1, stands @2) and JAL1 (fetched @4, stands @5) each
        // find both dead slots open: the buffer is empty or draining, so the
        // sequential guess and the guess behind it are both spent and squashed
        // (@3/@4 and @6/@7). By JAL2 the buffer holds the words the three-rank
        // issue stage has not consumed yet, so the capacity gate takes the
        // second dead slot back (@9 squashes one word, the slot behind it
        // fetches nothing); JAL3 finds both of its slots gated. 2 + 2 + 1 + 0.
        CHECK(r.stats.fetch_squashed_words == 5);
        CHECK(r.stats.branch_flushes == 0);
    }
    SECTION("three warps: the dead slots go to warps that are still eligible "
            "to fetch") {
        PipeRun r(3);
        r.run(prog);
        for (uint32_t w = 0; w < 3; ++w) {
            REQUIRE(r.reg(w, 0, 20) == 0);
            REQUIRE(r.reg(w, 0, 21) == 7);
        }
        // While every warp's buffer has room, the round-robin hands each dead
        // slot to another warp and the corrected PC is ready before the warp's
        // own next slot: the first JAL of every warp costs nothing. Once the
        // buffers fill, the warps whose buffers are full are skipped and the
        // pointer comes back to the redirecting warp inside the redirect's
        // two-cycle window, so the later JALs do spend dead slots — still well
        // below three lone warps' cost.
        CHECK(r.stats.fetch_squashed_words == 9);
        CHECK(r.stats.fetch_squashed_words < 3 * 5);
        CHECK(r.stats.branch_flushes == 0);
    }
}

// ---------------------------------------------------------------------------
// 4. Merge-then-switch through a spent run.
//
// A compare chain whose second branch's parked group re-diverges at the same
// rpc when it runs, so the exit JOIN it reaches pops TWO spent entries before
// switching into the first branch's parked group (a run of 2). The control
// keeps the parked group uniform, so the same JOIN pops one spent entry
// before switching (a run of 1 — a plain switch's cost).
//
//   0x00 CSRRS x1, lane_id
//   0x04 SETRPC J
//   0x08 BLT x1, x2, L1      divergent: lanes < x2 parked (E1)
//   0x0c SETRPC J
//   0x10 BLT x1, x3, L2      divergent among the rest: lanes < x3 parked (E2)
//   0x14 JAL J               the remainder reaches J: switch into E2's group
//   L2:
//   0x18 SETRPC J
//   0x1c BLT x1, x4, L3      E2's group: lanes < x4 parked (E4) — or uniform
//   0x20 ADDI x10, x0, 1
//   0x24 JAL J
//   L3:
//   0x28 ADDI x11, x0, 2
//   0x2c JAL J
//   L1:
//   0x30 ADDI x12, x0, 3
//   J:
//   0x34 JOIN
//   0x38 ADDI x13, x0, 4
//   0x3c ECALL
// ---------------------------------------------------------------------------
namespace {
std::vector<uint32_t> build_chain_shape() {
    return {
        CSRRS(1, isa::CSR_LANE_ID),  // 0x00
        SETRPC(0x34 - 0x04),         // 0x04
        BLT(1, 2, 0x30 - 0x08),      // 0x08 -> L1
        SETRPC(0x34 - 0x0c),         // 0x0c
        BLT(1, 3, 0x18 - 0x10),      // 0x10 -> L2
        JAL(0, 0x34 - 0x14),         // 0x14 -> J
        SETRPC(0x34 - 0x18),         // 0x18 L2
        BLT(1, 4, 0x28 - 0x1c),      // 0x1c -> L3
        ADDI(10, 0, 1),              // 0x20
        JAL(0, 0x34 - 0x24),         // 0x24 -> J
        ADDI(11, 0, 2),              // 0x28 L3
        JAL(0, 0x34 - 0x2c),         // 0x2c -> J
        ADDI(12, 0, 3),              // 0x30 L1
        JOIN(),                      // 0x34 J
        ADDI(13, 0, 4),              // 0x38
        ECALL(),                     // 0x3c
    };
}
}  // namespace

TEST_CASE("Reconvergence stack: a merge-then-switch through a spent run of two "
          "charges the two pops and the registered slot; a run of one is a plain "
          "switch",
          "[timing][divergence]") {
    SECTION("run of 2: the switched path issues JOIN + 14") {
        PipeRun r(1);
        r.config.kernel_args[1] = 8;   // x2: E1 parks lanes 0-7
        r.config.kernel_args[2] = 24;  // x3: E2 parks lanes 8-23
        r.config.kernel_args[3] = 16;  // x4: E4 parks lanes 8-15 out of E2's group
        r.run(build_chain_shape());
        // Every lane reaches the reconverged tail; each parked group ran its
        // own body once.
        for (uint32_t lane = 0; lane < 32; ++lane) CHECK(r.reg(0, lane, 13) == 4);
        for (uint32_t lane = 0; lane < 8; ++lane) CHECK(r.reg(0, lane, 12) == 3);
        for (uint32_t lane = 8; lane < 16; ++lane) CHECK(r.reg(0, lane, 11) == 2);
        for (uint32_t lane = 16; lane < 24; ++lane) CHECK(r.reg(0, lane, 10) == 1);
        // Three switches (into E2's, E4's and E1's groups) and one final
        // merge; the three divergent branches and the three switches flush.
        CHECK(r.stats.join_switches == 3);
        CHECK(r.stats.join_merges == 1);
        CHECK(r.stats.divergent_branches == 3);
        CHECK(r.stats.branch_flushes == 6);

        const WbRec* x11 = r.first(0, 11);  // E4's group's body (0x28)
        const WbRec* x12 = r.first(0, 12);  // E1's group's body (0x30)
        REQUIRE(x11);
        REQUIRE(x12);
        CAPTURE(x11->issue_cycle, x12->issue_cycle);
        // x11 @B -> JAL @B+1 (back-to-back) -> JOIN @B+8: the JAL is accepted
        // four registered edges after the evaluation that picked it (spec
        // §4.3), so it resolves correctly at EX3 seven cycles after that
        // evaluation and its shadow clears the cycle after, which is where the
        // JOIN is picked. That JOIN pops E4 and E2 (both spent) and finds E1
        // live: a run of 2. The resolve cycle takes the first pop, the walk
        // the second (+1), the switch's redirect leaves the registered slot
        // the cycle after (+2), the front end applies it (+3), and the refill
        // lands the first switched-path issue at JOIN + 14 = B+22 — two cycles
        // behind a plain switch's JOIN + 12.
        CHECK(x12->issue_cycle - x11->issue_cycle == 22);
    }
    SECTION("run of 1: the switched path issues JOIN + 12") {
        PipeRun r(1);
        r.config.kernel_args[1] = 8;   // x2: E1 parks lanes 0-7
        r.config.kernel_args[2] = 24;  // x3: E2 parks lanes 8-23
        r.config.kernel_args[3] = 8;   // x4 == x2: E2's group stays uniform at 0x1c
        r.run(build_chain_shape());
        for (uint32_t lane = 0; lane < 32; ++lane) CHECK(r.reg(0, lane, 13) == 4);
        for (uint32_t lane = 0; lane < 8; ++lane) CHECK(r.reg(0, lane, 12) == 3);
        for (uint32_t lane = 8; lane < 24; ++lane) CHECK(r.reg(0, lane, 10) == 1);
        CHECK(r.stats.join_switches == 2);
        CHECK(r.stats.join_merges == 1);
        CHECK(r.stats.divergent_branches == 2);
        CHECK(r.stats.branch_flushes == 4);

        const WbRec* x10 = r.first(0, 10);  // E2's group's body (0x20)
        const WbRec* x12 = r.first(0, 12);
        REQUIRE(x10);
        REQUIRE(x12);
        CAPTURE(x10->issue_cycle, x12->issue_cycle);
        // x10 @B -> JAL @B+1 -> JOIN @B+8 pops E2 (spent) and switches into
        // E1 in the resolve cycle itself: JOIN + 12 = B+20.
        CHECK(x12->issue_cycle - x10->issue_cycle == 20);
    }
}

// ---------------------------------------------------------------------------
// 5. Per-warp walks and the redirect slot, at the ALU.
// ---------------------------------------------------------------------------
TEST_CASE("Reconvergence stack: walks are per warp -- a second multi-merge during "
          "another warp's walk is charged its own full run",
          "[timing][divergence]") {
    // Baseline: a single-entry merge clears the shadow on the resolve cycle;
    // a three-entry merge holds it two cycles longer (the resolve pops one,
    // the walk two).
    uint64_t single = 0;
    {
        AluFixture f;
        single = f.ticks_until_shadow_clears(AluFixture::join(0, DivergenceOutcome::JOIN_MERGE, 1));
    }
    uint64_t triple = 0;
    {
        AluFixture f;
        triple = f.ticks_until_shadow_clears(AluFixture::join(0, DivergenceOutcome::JOIN_MERGE, 3));
    }
    CAPTURE(single, triple);
    REQUIRE(triple == single + 2);

    // Two warps: warp 0's three-entry merge, then warp 1's one tick later.
    // Warp 1 resolves while warp 0 is still walking; it walks its own run,
    // so its shadow clears exactly one tick after warp 0's — not on its
    // resolve cycle, which a single shared drain counter falling back to a
    // one-cycle resolve would give.
    AluFixture f;
    f.tracker.note_branch_issued(0);
    f.tracker.note_branch_issued(1);
    f.tracker.commit();
    f.alu.accept(AluFixture::join(0, DivergenceOutcome::JOIN_MERGE, 3), 0);
    f.tick();
    f.alu.accept(AluFixture::join(1, DivergenceOutcome::JOIN_MERGE, 3), 1);
    uint64_t clear0 = 0;
    uint64_t clear1 = 0;
    for (uint64_t n = 1; n <= 40 && (clear0 == 0 || clear1 == 0); ++n) {
        f.tick();
        if (clear0 == 0 && !f.tracker.current_in_flight(0)) clear0 = f.tick_count;
        if (clear1 == 0 && !f.tracker.current_in_flight(1)) clear1 = f.tick_count;
    }
    CAPTURE(clear0, clear1);
    REQUIRE(clear0 == triple);
    REQUIRE(clear1 == clear0 + 1);
}

TEST_CASE("Reconvergence stack: a switch-ending walk's redirect leaves the per-warp "
          "slot after the walk, behind the ALU's own redirect",
          "[timing][divergence]") {
    // A JOIN_SWITCH through a spent run of 1 redirects on its resolve cycle;
    // through a run of 2 it walks one pop and the slot presents the cycle
    // after — resolve + 2.
    auto redirect_tick = [](uint32_t drained, bool collide) {
        AluFixture f;
        f.tracker.note_branch_issued(0);
        f.tracker.note_branch_issued(2);
        f.tracker.commit();
        f.alu.accept(AluFixture::join(0, DivergenceOutcome::JOIN_SWITCH, drained, 0x40, 0x80), 0);
        uint64_t resolve = 0;
        uint64_t redirect0 = 0;
        uint64_t redirect2 = 0;
        for (uint64_t n = 1; n <= 20; ++n) {
            // The colliding branch is accepted so that its resolve lands on
            // the cycle the slot would otherwise go out (resolve + 2).
            if (collide && n == 3) {
                f.alu.accept(AluFixture::mispredicted_branch(2, 0x10, 0x100), n);
            }
            f.tracker.seed_next();
            f.alu.seed_next();
            f.alu.evaluate();
            const RedirectRequest& req = f.alu.next_redirect();
            if (req.valid && req.warp_id == 0 && redirect0 == 0) redirect0 = n;
            if (req.valid && req.warp_id == 2 && redirect2 == 0) redirect2 = n;
            if (resolve == 0 && f.stats.join_switches == 1) resolve = n;
            f.alu.commit();
            f.tracker.commit();
        }
        return std::array<uint64_t, 3>{resolve, redirect0, redirect2};
    };

    const auto plain = redirect_tick(1, false);
    CAPTURE(plain[0], plain[1]);
    REQUIRE(plain[0] != 0);
    REQUIRE(plain[1] == plain[0]);           // run of 1: the resolve cycle

    const auto walked = redirect_tick(2, false);
    CAPTURE(walked[0], walked[1]);
    REQUIRE(walked[0] == plain[0]);
    REQUIRE(walked[1] == walked[0] + 2);     // one walked pop, then the slot

    // The ALU's own resolve claims the channel on the slot's cycle: the slot
    // holds one more cycle and goes out behind it.
    const auto contended = redirect_tick(2, true);
    CAPTURE(contended[0], contended[1], contended[2]);
    REQUIRE(contended[0] == plain[0]);
    REQUIRE(contended[2] == contended[0] + 2);
    REQUIRE(contended[1] == contended[0] + 3);
}
