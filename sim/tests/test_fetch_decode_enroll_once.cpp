#include "catch.hpp"
#include "gpu_sim/config.h"
#include "gpu_sim/decoder.h"
#include "gpu_sim/functional/functional_model.h"
#include "gpu_sim/isa.h"
#include "gpu_sim/stats.h"
#include "gpu_sim/timing/branch_predictor.h"
#include "gpu_sim/timing/decode_stage.h"
#include "gpu_sim/timing/fetch_stage.h"
#include "gpu_sim/timing/timing_model.h"
#include "rv32_encode.h"

#include <array>
#include <memory>
#include <vector>

using namespace gpu_sim;

// Fetch -> decode enrollment must be exactly-once (spec sec 4.1/4.2): every
// word that leaves the fetch->decode register is pushed into its warp's
// instruction buffer once and only once. The functional model executes at
// ISSUE, so a word enrolled twice is executed twice — an architectural fault,
// not a cycle-count discrepancy.
//
// Two independent properties are covered here:
//   1. The fetch-side eligibility accounting keeps decode's pending slot from
//      ever holding a carried-forward entry, which is what keeps fetch's
//      READY/STALL view (the COMMITTED decode-busy bit) and decode's own
//      consume decision (its STAGED pending slot, which a redirect may drop
//      mid-cycle) from ever disagreeing.
//   2. The stage-level behavior when those two views ARE made to disagree.

namespace {

// Drives FetchStage + DecodeStage in the exact sweep order TimingModel::tick()
// uses for the frontend: top-of-tick seed, fetch.evaluate(), decode.evaluate(),
// then the commit phase (fetch, decode, per-warp buffer + PC/active).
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

    // Number of entries in warp w's buffer whose PC equals `pc`. Drains the
    // buffer (test-only pop) — call once, at the end of a scenario.
    uint32_t drain_count_pc(uint32_t w, uint32_t pc) {
        uint32_t hits = 0;
        while (!warps[w].instr_buffer.is_empty()) {
            if (warps[w].instr_buffer.front().pc == pc) ++hits;
            warps[w].instr_buffer.pop();
        }
        return hits;
    }
};

}  // namespace

// The decode-pending slot is the precondition for any disagreement between
// fetch's READY/STALL view and decode's consume decision: fetch reads the
// COMMITTED decode-busy bit, while decode decides against its STAGED pending
// slot, and only a redirect can make the two differ. The fetch eligibility
// scan reserves a buffer slot for each of the (at most two) in-flight words
// already destined for a warp plus the new pick, so a word that reaches decode
// always finds room and the pending slot is never carried forward. This test
// pins that invariant on the stage pair directly: were the committed-output
// term dropped from `inflight_to_w`, decode would go pending and fetch would
// take its backpressure-hold path.
TEST_CASE("Frontend: fetch eligibility keeps decode's pending slot empty",
          "[timing][frontend]") {
    const uint32_t kDepth = GENERATE(1u, 2u, 3u);
    FrontendFixture f(4, kDepth);
    for (uint32_t w = 0; w < 4; ++w) f.warps[w].reset(w * 0x100);
    // A distinct ADDI per word so every enrollment is identifiable.
    for (uint32_t word = 0; word < 512; ++word) {
        f.imem.write(word, ADDI(5, 0, static_cast<int32_t>(word & 0x7F)));
    }

    // No consumer pops the buffers, so they saturate — the state in which a
    // decode-side stall would surface if the accounting were short a slot.
    for (int cycle = 0; cycle < 200; ++cycle) {
        f.tick();
        REQUIRE(f.decode->current_pending_warp() == std::nullopt);
    }
    // The backpressure-hold path is the fetch-side witness of the same state.
    REQUIRE(f.stats.fetch_skip_backpressure == 0);
}

// The stage-level mechanism probe for the exactly-once property.
//
// The scenario: decode holds a committed pending entry for warp 0, the
// fetch->decode register holds a word for warp 1, and a redirect names warp 0.
// Fetch reads the COMMITTED decode-busy bit (still set), so it holds warp 1's
// word in the fetch->decode register. Decode applies the redirect-invalidate to
// its STAGED pending slot, which empties it — so a carry-forward guard reading
// that staged slot would fall through and consume warp 1's word in the very
// cycle fetch decided to hold it, and the next cycle would present the
// identical word again to an empty pending slot. Decode gates its pull on the
// COMMITTED pending bit instead — the same bit it exports as busy — so producer
// and consumer cannot disagree about what was consumed.
//
// The pending state this fixture pre-arms cannot arise from the fetch stage's
// own eligibility accounting (pinned by the test above) — the buffer is filled
// behind fetch's back with the test-only immediate push. The probe therefore
// guards the redirect-drop path against a hazard that the eligibility
// accounting keeps unreachable: it is the coupling that makes that accounting
// load-bearing for architectural correctness and not merely for throughput.
TEST_CASE("Frontend: a redirect-dropped pending decode must not re-consume the "
          "held fetch word",
          "[timing][frontend]") {
    FrontendFixture f(2, 2);
    f.warps[0].reset(0x000);
    f.warps[1].reset(0x040);
    // Warp 1 starts inactive so the first pick is deterministically warp 0.
    f.warps[1].active_.initialize(false);

    const uint32_t kWarp1Pc = 0x040;
    f.imem.write(0x000 / 4, ADDI(5, 0, 7));    // warp 0's word
    f.imem.write(kWarp1Pc / 4, ADDI(6, 0, 9));  // warp 1's word — the one at risk
    f.imem.write(0x044 / 4, ADDI(7, 0, 11));
    f.imem.write(0x080 / 4, ADDI(8, 0, 13));    // warp 0's redirect target

    // Cycle 1: fetch picks warp 0's word into the fetch->decode register.
    f.tick();
    REQUIRE(f.fetch->current_output().has_value());
    REQUIRE(f.fetch->current_output()->warp_id == 0);

    // Fill warp 0's buffer behind fetch's back so decode's push fails and the
    // pending slot carries forward.
    f.warps[0].instr_buffer.push(BufferEntry{});
    f.warps[0].instr_buffer.push(BufferEntry{});
    REQUIRE(f.warps[0].instr_buffer.is_full());

    // Cycle 2: decode loads warp 0's word into its rank (spec §4.2's one
    // registered decode rank); nothing is pending yet.
    f.tick();
    REQUIRE(f.decode->current_rank_warp() == std::optional<uint32_t>(0));
    REQUIRE(f.decode->current_pending_warp() == std::nullopt);

    // Cycle 3: the rank's push is refused (buffer full) — the entry moves
    // into the pending slot, which is the backpressure fetch reads from the
    // next cycle on.
    f.tick();
    REQUIRE(f.decode->current_pending_warp() == std::optional<uint32_t>(0));

    // Cycle 4: warp 1 becomes eligible; fetch parks its word in the
    // fetch->decode register while decode is still pending on warp 0.
    f.warps[1].active_.initialize(true);
    f.tick();
    REQUIRE(f.decode->current_pending_warp() == std::optional<uint32_t>(0));
    REQUIRE(f.fetch->current_output().has_value());
    REQUIRE(f.fetch->current_output()->warp_id == 1);
    REQUIRE(f.fetch->current_output()->pc == kWarp1Pc);

    // Cycle 5: warp 0's branch resolves as a mispredict. Fetch captures the
    // COMBINATIONAL-backward transient into its boundary register (the test
    // hook stands in for alu->next_redirect()); nothing is applied yet, and
    // fetch holds warp 1's word against decode's committed busy bit.
    const uint64_t backpressure_before = f.stats.fetch_skip_backpressure;
    f.fetch->set_redirect_request_override(true, 0, 0x080);
    f.tick();
    f.fetch->clear_redirect_request_override();
    REQUIRE(f.stats.fetch_skip_backpressure == backpressure_before + 1);
    REQUIRE(f.decode->current_pending_warp() == std::optional<uint32_t>(0));
    REQUIRE_FALSE(f.warps[0].instr_buffer.is_empty());

    // Cycle 6: the registered redirect applies at both stages from the same
    // committed copy: fetch flushes warp 0's buffer, decode drops its pending
    // entry. Fetch still read decode's committed busy bit — which the drop
    // does not clear until the cycle boundary — so it held warp 1's word
    // again rather than presenting it a second time.
    f.tick();
    REQUIRE(f.stats.fetch_skip_backpressure == backpressure_before + 2);
    REQUIRE(f.fetch->current_output().has_value());
    REQUIRE(f.fetch->current_output()->pc == kWarp1Pc);
    // Decode dropped its pending entry and enrolled nothing: its committed
    // busy bit — the bit fetch read when it decided to hold — stands for the
    // whole cycle, so the held word cannot be consumed behind the hold.
    REQUIRE(f.decode->current_pending_warp() == std::nullopt);
    REQUIRE(f.decode->current_rank_warp() == std::nullopt);
    REQUIRE(f.warps[1].instr_buffer.is_empty());
    REQUIRE(f.warps[0].instr_buffer.is_empty());  // flushed by the redirect
    REQUIRE(f.warps[0].pc_.current() == 0x080);

    // Cycle 7: the held word is still in the fetch->decode register and
    // decode's pending slot is empty — this is the cycle that loads it into
    // the rank; cycle 8 pushes it.
    f.tick();
    REQUIRE(f.decode->current_rank_warp() == std::optional<uint32_t>(1));
    REQUIRE(f.warps[1].instr_buffer.is_empty());
    f.tick();
    REQUIRE(f.warps[1].instr_buffer.size() == 1);
    REQUIRE(f.warps[1].instr_buffer.front().pc == kWarp1Pc);

    // The exactly-once property: warp 1's word appears in its buffer once.
    REQUIRE(f.drain_count_pc(1, kWarp1Pc) == 1);
}

// End-to-end guard on the same property through the real TimingModel sweep: a
// mispredicting multi-warp loop at every instruction-buffer depth. The
// backpressure counter increments only on fetch's hold path, which requires
// decode's committed pending bit to be set — the precondition for the
// stage-level hazard above — so pinning it at zero pins the precondition as
// unreachable end to end. The architectural checks are the second witness: a
// doubly-enrolled word is executed twice by the functional model at issue, and
// the skipped-path register must stay untouched.
TEST_CASE("Frontend: mispredicting multi-warp loop enrolls each word once",
          "[timing][frontend][integration]") {
    const uint32_t kWarps = GENERATE(1u, 4u, 8u);
    const uint32_t kDepth = GENERATE(1u, 2u, 3u);

    SimConfig config;
    config.num_warps = kWarps;
    config.start_pc = 0;
    config.instruction_buffer_depth = kDepth;
    config.external_memory_latency_cycles = 10;
    FunctionalModel model(config);

    // 0:  x1 = 0            (iteration counter)
    // 4:  x2 = 10           (trip count)
    // 8:  x5 = 0            (executed-body counter)
    // 12: x1 += 1                                   <- loop head
    // 16: if (x1 != 0) goto 24     forward+taken => mispredicted every pass
    // 20: x4 = 99                  wrong path — must never execute
    // 24: x5 += 1
    // 28: if (x1 < x2) goto 12     backward+taken => mispredicted on exit
    // 32: x3 = 7
    // 36: ecall
    const std::vector<uint32_t> program = {
        ADDI(1, 0, 0),   ADDI(2, 0, 10), ADDI(5, 0, 0),  ADDI(1, 1, 1),
        BNE(1, 0, 8),    ADDI(4, 0, 99), ADDI(5, 5, 1),  BLT(1, 2, -16),
        ADDI(3, 0, 7),   ECALL(),
    };
    for (size_t i = 0; i < program.size(); ++i) {
        model.instruction_memory().write(static_cast<uint32_t>(i), program[i]);
    }
    model.init_kernel(config);

    Stats stats;
    TimingModel timing(config, model, stats);
    timing.run(200000);

    for (uint32_t w = 0; w < kWarps; ++w) {
        REQUIRE(model.register_file().read(w, 0, 1) == 10);  // one increment per pass
        REQUIRE(model.register_file().read(w, 0, 5) == 10);  // body executed once per pass
        REQUIRE(model.register_file().read(w, 0, 4) == 0);   // skipped path never executed
        REQUIRE(model.register_file().read(w, 0, 3) == 7);
    }
    REQUIRE(stats.fetch_skip_backpressure == 0);
}
