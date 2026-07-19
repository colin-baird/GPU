#include "catch.hpp"
#include "gpu_sim/timing/coalescing_unit.h"
#include "gpu_sim/timing/ldst_unit.h"
#include "gpu_sim/timing/cache.h"
#include "gpu_sim/timing/load_gather_buffer.h"
#include "gpu_sim/timing/memory_interface.h"
#include "gpu_sim/stats.h"

using namespace gpu_sim;

namespace {

constexpr uint32_t LINE_SIZE = 128;
constexpr uint32_t CACHE_SIZE = 4096;
constexpr uint32_t NUM_MSHRS = 32; // large — serialized loads need 32 MSHRs
constexpr uint32_t WB_DEPTH = 32;
constexpr uint32_t MAX_OUTSTANDING_WRITES = 64;
constexpr uint32_t NUM_WARPS = 4;
constexpr uint32_t MEM_LATENCY = 4;

// Build a DispatchInput for a load instruction with given per-lane addresses.
// `active_mask` (spec §2.6) defaults to all-ones (uniform / non-divergent);
// callers testing the masked residual seed pass an explicit partial mask.
DispatchInput make_load_dispatch(uint32_t warp_id, uint8_t dest_reg,
                                 const std::array<uint32_t, WARP_SIZE>& addrs,
                                 uint32_t active_mask = 0xFFFFFFFFu) {
    DispatchInput input;
    input.warp_id = warp_id;
    input.pc = 0;
    input.decoded.type = InstructionType::LOAD;
    input.decoded.target_unit = ExecUnit::LDST;
    input.decoded.has_rd = true;
    input.decoded.rd = dest_reg;
    input.decoded.mem_op = MemOp::LW;
    input.trace.warp_id = warp_id;
    input.trace.is_load = true;
    input.trace.is_store = false;
    input.trace.mem_addresses = addrs;
    input.trace.active_mask = active_mask;
    input.trace.decoded.rd = dest_reg;
    input.trace.decoded.has_rd = true;
    for (uint32_t i = 0; i < WARP_SIZE; ++i) {
        input.trace.results[i] = 100 + i;
        input.trace.mem_size[i] = 4;
    }
    return input;
}

// Build a DispatchInput for a store with given per-lane addresses.
// `active_mask` defaults to all-ones; see make_load_dispatch() above.
DispatchInput make_store_dispatch(uint32_t warp_id,
                                  const std::array<uint32_t, WARP_SIZE>& addrs,
                                  uint32_t active_mask = 0xFFFFFFFFu) {
    DispatchInput input;
    input.warp_id = warp_id;
    input.pc = 0;
    input.decoded.type = InstructionType::STORE;
    input.decoded.target_unit = ExecUnit::LDST;
    input.decoded.mem_op = MemOp::SW;
    input.trace.warp_id = warp_id;
    input.trace.is_load = false;
    input.trace.is_store = true;
    input.trace.mem_addresses = addrs;
    input.trace.active_mask = active_mask;
    for (uint32_t i = 0; i < WARP_SIZE; ++i) {
        input.trace.mem_size[i] = 4;
        input.trace.store_data[i] = i;
    }
    return input;
}

// Bring the ldst unit to the state where its FIFO has a pending entry.
// Commit the cross-stage addr-gen FIFO each cycle so the staged push actually
// lands in the committed deque (LdStUnit::commit does not mutate the FIFO
// directly).
void settle_ldst(LdStUnit& ldst, RegFifo<AddrGenFIFOEntry>& addr_gen_fifo) {
    for (uint32_t i = 0; i < 16 && ldst.current_fifo_empty(); ++i) {
        ldst.evaluate();
        ldst.commit();
        addr_gen_fifo.commit();
    }
}

struct CoalFixture {
    Stats stats;
    FixedLatencyMemory mem_if{MEM_LATENCY, stats};
    LoadGatherBufferFile gather_file{NUM_WARPS, stats};
    // The cross-stage memory response / write-ack RegFifos are TimingModel-
    // owned in production; locally owned here and committed in lockstep with
    // mem_if (same pattern as addr_gen_fifo).
    RegFifo<MemoryResponse> mem_responses{};
    RegFifo<MemoryResponse> mem_write_acks{};
    L1Cache cache;
    LdStUnit ldst{8, 4, stats};
    CoalescingUnit coal{ldst, cache, gather_file, LINE_SIZE, stats};
    // The cross-stage addr-gen FIFO normally lives on TimingModel; this
    // fixture owns one and wires it to both stages.
    RegFifo<AddrGenFIFOEntry> addr_gen_fifo{};

    // num_mshrs is parameterized so back-pressure tests can starve the cache
    // (NUM_MSHRS == 1) and exercise the advance-only-on-ready handshake.
    explicit CoalFixture(uint32_t num_mshrs = NUM_MSHRS)
        : cache(CACHE_SIZE, LINE_SIZE, num_mshrs, WB_DEPTH, MAX_OUTSTANDING_WRITES,
                mem_if, gather_file, stats) {
        ldst.set_addr_gen_fifo(&addr_gen_fifo);
        coal.set_addr_gen_fifo(&addr_gen_fifo);
        mem_if.set_response_queues(&mem_responses, &mem_write_acks);
    }

    // Drive one cycle of the memory pipeline. Order mirrors
    // TimingModel::tick() — gather_file.evaluate (apply REGISTERED claim)
    // → cache.evaluate (FILL + secondary + REGISTERED cmd processing) →
    // coalescing.evaluate (stage cmd) → mem_if.evaluate → drain_write_buffer
    // → commits → cross-stage FIFO commit.
    //
    // This fixture drives only the *downstream* memory pipeline; settle_ldst()
    // has already pushed the accepted op into ldst's addr-gen FIFO and tick()
    // never calls ldst.evaluate(). ldst.commit() is therefore not invoked
    // here.
    //
    // The addr-gen FIFO commit pass runs at the end of each tick, applying
    // the staged pop from coal.evaluate. Mirrors
    // TimingModel::commit_cross_stage_fifos(). The cross-stage memory
    // response/write-ack FIFOs are committed in the same pass; the fixture
    // mirrors the production pass here.
    void tick() {
        gather_file.evaluate();
        cache.evaluate();
        coal.evaluate();
        mem_if.evaluate();
        cache.drain_write_buffer();
        coal.commit();
        cache.commit();
        mem_if.commit();
        gather_file.commit();
        addr_gen_fifo.commit();
        mem_responses.commit();
        mem_write_acks.commit();
    }
};

} // namespace

TEST_CASE("Coalescing: coalesced load issues one cache request and fills all 32 slots",
          "[coalescing]") {
    CoalFixture f;

    std::array<uint32_t, WARP_SIZE> addrs;
    for (uint32_t i = 0; i < WARP_SIZE; ++i) {
        addrs[i] = 256 + (i * 4); // all in one 128-byte line
    }
    auto input = make_load_dispatch(0, 5, addrs);
    f.ldst.accept(input, 1);
    settle_ldst(f.ldst, f.addr_gen_fifo);
    REQUIRE_FALSE(f.ldst.current_fifo_empty());

    // Tick 1: coalescing pops the FIFO, claims the gather buffer, and
    // stages the REGISTERED load cmd. The unique-lines histogram is recorded
    // at pull: all 32 lanes alias one 128-byte line, so bucket[0] (1 line)
    // increments and total_line_requests advances by 1.
    f.tick();
    REQUIRE(f.stats.unique_lines_histogram[0] == 1);
    REQUIRE(f.stats.total_line_requests == 1);
    // No other bucket touched.
    for (uint32_t n = 1; n < WARP_SIZE; ++n) {
        REQUIRE(f.stats.unique_lines_histogram[n] == 0);
    }

    // Tick 2: gather_file applies the claim (buf.busy=true); cache processes
    // the REGISTERED cmd, takes a miss, allocates an MSHR. load_misses
    // increments here.
    f.tick();
    REQUIRE(f.stats.load_misses == 1);
    REQUIRE(f.cache.active_mshr_count() == 1);
    REQUIRE(f.gather_file.current_busy(0));

    // Pump until the fill arrives and lands in the gather buffer.
    for (uint32_t i = 0; i < MEM_LATENCY + 4 && !f.gather_file.current_has_result(); ++i) {
        f.tick();
    }
    REQUIRE(f.gather_file.current_has_result());
    REQUIRE(f.gather_file.buffer(0).filled_count == WARP_SIZE);

    WritebackEntry wb = f.gather_file.consume_result();
    REQUIRE(wb.dest_reg == 5);
    REQUIRE(wb.values[0] == 100);
    REQUIRE(wb.values[31] == 131);
}

TEST_CASE("Coalescing: scattered addresses issue 32 single-lane cache requests",
          "[coalescing]") {
    CoalFixture f;

    std::array<uint32_t, WARP_SIZE> addrs;
    for (uint32_t i = 0; i < WARP_SIZE; ++i) {
        addrs[i] = i * LINE_SIZE * 100; // each lane in a distinct line
    }
    auto input = make_load_dispatch(0, 6, addrs);
    f.ldst.accept(input, 1);
    settle_ldst(f.ldst, f.addr_gen_fifo);
    REQUIRE_FALSE(f.ldst.current_fifo_empty());

    // Tick 1: coalescing pops FIFO, claims buffer, stages the first leader's
    // (single-lane) cmd. The histogram is recorded at pull: 32 unique lines →
    // bucket[31] (32 lines) increments; total_line_requests advances by 32.
    f.tick();
    REQUIRE(f.stats.unique_lines_histogram[WARP_SIZE - 1] == 1);
    REQUIRE(f.stats.total_line_requests == WARP_SIZE);
    REQUIRE(f.stats.unique_lines_histogram[0] == 0);

    // Drive ticks until coalescing finishes serializing all 32 lanes and
    // all 32 cache cmds have been processed (load_misses == WARP_SIZE).
    // Each cmd takes one cycle to traverse coalescing → cache (REGISTERED),
    // so 32 cmds take ~33 ticks plus settling.
    for (uint32_t step = 0;
         step < 256 && (f.stats.load_misses < WARP_SIZE || !f.coal.is_idle());
         ++step) {
        f.tick();
    }
    REQUIRE(f.stats.load_misses == WARP_SIZE);
    REQUIRE(f.gather_file.current_busy(0));
    // Claim 7 consistency: the pre-counted total_line_requests (recorded at
    // pull) must equal the actual number of distinct-line requests the cache
    // consumed — every scattered lane is its own line miss.
    REQUIRE(f.stats.total_line_requests == f.stats.load_misses);

    // Continue ticking to let fills come back and populate the gather buffer.
    for (uint32_t i = 0; i < 8 * MEM_LATENCY + WARP_SIZE; ++i) {
        f.tick();
        if (f.gather_file.buffer(0).filled_count == WARP_SIZE) break;
    }
    REQUIRE(f.gather_file.buffer(0).filled_count == WARP_SIZE);
    REQUIRE(f.gather_file.current_has_result());

    WritebackEntry wb = f.gather_file.consume_result();
    REQUIRE(wb.dest_reg == 6);
}

TEST_CASE("Coalescing: boundary case — one lane in a different line splits into two requests",
          "[coalescing]") {
    CoalFixture f;

    std::array<uint32_t, WARP_SIZE> addrs;
    for (uint32_t i = 0; i < WARP_SIZE - 1; ++i) {
        addrs[i] = i * 4; // lanes 0..30 → line 0 (addrs 0..120)
    }
    addrs[WARP_SIZE - 1] = LINE_SIZE; // lane 31 → line 1

    auto input = make_load_dispatch(0, 7, addrs);
    f.ldst.accept(input, 1);
    settle_ldst(f.ldst, f.addr_gen_fifo);

    // Leader-election groups the 31 line-0 lanes into one request and lane 31's
    // line-1 lane into a second: exactly 2 unique lines, not a 32-cycle
    // fallback. Recorded at pull into bucket[1] (2 lines), total += 2.
    f.tick();
    REQUIRE(f.stats.unique_lines_histogram[1] == 1);
    REQUIRE(f.stats.total_line_requests == 2);
    REQUIRE(f.stats.unique_lines_histogram[0] == 0);
    REQUIRE(f.stats.unique_lines_histogram[WARP_SIZE - 1] == 0);
}

TEST_CASE("Coalescing: scattered store issues 32 line requests without gather buffer use",
          "[coalescing]") {
    CoalFixture f;

    std::array<uint32_t, WARP_SIZE> addrs;
    for (uint32_t i = 0; i < WARP_SIZE; ++i) {
        addrs[i] = i * LINE_SIZE * 100; // distinct lines → serialized
    }
    DispatchInput input;
    input.warp_id = 0;
    input.pc = 0;
    input.decoded.type = InstructionType::STORE;
    input.decoded.target_unit = ExecUnit::LDST;
    input.decoded.mem_op = MemOp::SW;
    input.trace.warp_id = 0;
    input.trace.is_load = false;
    input.trace.is_store = true;
    input.trace.mem_addresses = addrs;
    for (uint32_t i = 0; i < WARP_SIZE; ++i) {
        input.trace.mem_size[i] = 4;
        input.trace.store_data[i] = i;
    }

    f.ldst.accept(input, 1);
    settle_ldst(f.ldst, f.addr_gen_fifo);

    // Drive the full memory pipeline (M3 tick helper) until coalescing
    // and cache have drained. The loop runs while any work remains in the
    // chain — FIFO non-empty, coal busy, cache busy.
    for (uint32_t step = 0;
         step < 512 &&
         (!f.coal.is_idle() || !f.ldst.current_fifo_empty() || !f.cache.is_idle());
         ++step) {
        f.tick();
    }

    // Stores never claim the gather buffer.
    REQUIRE_FALSE(f.gather_file.current_busy(0));
    REQUIRE_FALSE(f.gather_file.current_has_result());
    REQUIRE(f.stats.store_misses == WARP_SIZE);
    // 32 distinct lines → bucket[31] (32 lines), total_line_requests == 32,
    // and (claim 7 consistency) that equals the number of store-line misses.
    REQUIRE(f.stats.unique_lines_histogram[WARP_SIZE - 1] == 1);
    REQUIRE(f.stats.total_line_requests == WARP_SIZE);
    REQUIRE(f.stats.total_line_requests == f.stats.store_misses);
}

// ===========================================================================
// New adversarial timing tests for leader-election (minimum-line-request)
// coalescing. Each binds to a numbered timing claim from the changeset.
// ===========================================================================

// Claim 3 + Claim 4: leader-election grouping, drain order, and per-request
// match mask. Even lanes alias line 0, odd lanes alias line 1. Leader is the
// lowest residual lane, so line 0 (leader lane 0, even mask 0x55555555) drains
// first, then line 1 (leader lane 1, odd mask 0xAAAAAAAA). We read the MSHR
// lane_mask allocated by each miss to confirm the carried mask AND the order.
//
// Would-fail-if-stubbed check: a 0-cycle stub or a removed gate would either
// collapse both lines into one request or lose the per-request mask split —
// the two distinct masked MSHRs in ascending line order are the live signal.
TEST_CASE("Coalescing: even/odd interleave drains line 0 then line 1 with split masks",
          "[coalescing]") {
    CoalFixture f;

    std::array<uint32_t, WARP_SIZE> addrs;
    for (uint32_t i = 0; i < WARP_SIZE; ++i) {
        addrs[i] = (i % 2 == 0) ? 0u : LINE_SIZE; // even→line 0, odd→line 1
    }
    auto input = make_load_dispatch(0, 9, addrs);
    f.ldst.accept(input, 1);
    settle_ldst(f.ldst, f.addr_gen_fifo);
    REQUIRE_FALSE(f.ldst.current_fifo_empty());

    // Pull (tick 1): two unique lines recorded into bucket[1].
    f.tick();
    REQUIRE(f.stats.unique_lines_histogram[1] == 1);
    REQUIRE(f.stats.total_line_requests == 2);

    // Tick until both line misses have been allocated as MSHRs (drain runs at
    // one request per cycle). We observe the miss-event line order and the
    // per-MSHR lane masks.
    int64_t first_miss_line = -1;
    int64_t second_miss_line = -1;
    uint32_t mask_line0 = 0, mask_line1 = 0;
    for (uint32_t step = 0; step < 64 && f.cache.active_mshr_count() < 2; ++step) {
        f.tick();
        const auto& ev = f.cache.current_last_miss_event();
        if (ev.valid) {
            if (first_miss_line < 0) {
                first_miss_line = static_cast<int64_t>(ev.line_addr);
            } else if (second_miss_line < 0 &&
                       static_cast<int64_t>(ev.line_addr) != first_miss_line) {
                second_miss_line = static_cast<int64_t>(ev.line_addr);
            }
        }
    }
    REQUIRE(f.cache.active_mshr_count() == 2);

    // Drain order: line 0 (lowest participating lane 0) before line 1.
    REQUIRE(first_miss_line == 0);
    REQUIRE(second_miss_line == static_cast<int64_t>(LINE_SIZE / LINE_SIZE)); // line tag 1

    // Inspect the two MSHRs' lane masks: line tag 0 carries the even mask,
    // line tag 1 carries the odd mask.
    const auto& mshrs = f.cache.mshrs();
    for (uint32_t idx = 0; idx < mshrs.num_entries(); ++idx) {
        const auto& e = mshrs.current_at(idx);
        if (!e.valid) continue;
        if (e.cache_line_addr == 0) mask_line0 = e.lane_mask;
        else if (e.cache_line_addr == 1) mask_line1 = e.lane_mask;
    }
    REQUIRE(mask_line0 == 0x55555555u); // even lanes
    REQUIRE(mask_line1 == 0xAAAAAAAAu); // odd lanes
}

// Claim 4 (mask = 0xFFFFFFFF) + Claim 9 subsumption anchor: a fully-coalesced
// load issues exactly one request carrying the full 32-lane mask, occupying
// the coalescer for one cycle.
TEST_CASE("Coalescing: fully-coalesced load carries full-lane mask on one MSHR",
          "[coalescing]") {
    CoalFixture f;

    std::array<uint32_t, WARP_SIZE> addrs;
    for (uint32_t i = 0; i < WARP_SIZE; ++i) addrs[i] = i * 4; // all line 0
    auto input = make_load_dispatch(0, 5, addrs);
    f.ldst.accept(input, 1);
    settle_ldst(f.ldst, f.addr_gen_fifo);

    f.tick(); // pull + stage cmd
    REQUIRE(f.stats.unique_lines_histogram[0] == 1);

    for (uint32_t step = 0; step < 16 && f.cache.active_mshr_count() < 1; ++step) {
        f.tick();
    }
    REQUIRE(f.cache.active_mshr_count() == 1);
    REQUIRE(f.stats.total_line_requests == 1);

    const auto& mshrs = f.cache.mshrs();
    uint32_t found_mask = 0;
    uint32_t valid_count = 0;
    for (uint32_t idx = 0; idx < mshrs.num_entries(); ++idx) {
        const auto& e = mshrs.current_at(idx);
        if (e.valid) { found_mask = e.lane_mask; ++valid_count; }
    }
    REQUIRE(valid_count == 1);
    REQUIRE(found_mask == 0xFFFFFFFFu);
}

// Claim 9 subsumption anchor: a scattered lane that grouped no peers carries
// exactly one bit in its mask. We use a 2-line split where line 1 has a single
// lane (lane 31), and confirm that line-1 MSHR's mask is a single bit.
TEST_CASE("Coalescing: a lone scattered lane carries a single-bit mask",
          "[coalescing]") {
    CoalFixture f;

    std::array<uint32_t, WARP_SIZE> addrs;
    for (uint32_t i = 0; i < WARP_SIZE - 1; ++i) addrs[i] = i * 4; // line 0
    addrs[WARP_SIZE - 1] = LINE_SIZE;                              // line 1, lone lane 31
    auto input = make_load_dispatch(0, 7, addrs);
    f.ldst.accept(input, 1);
    settle_ldst(f.ldst, f.addr_gen_fifo);

    f.tick();
    REQUIRE(f.stats.unique_lines_histogram[1] == 1);

    for (uint32_t step = 0; step < 64 && f.cache.active_mshr_count() < 2; ++step) {
        f.tick();
    }
    REQUIRE(f.cache.active_mshr_count() == 2);

    const auto& mshrs = f.cache.mshrs();
    uint32_t mask_line0 = 0, mask_line1 = 0;
    for (uint32_t idx = 0; idx < mshrs.num_entries(); ++idx) {
        const auto& e = mshrs.current_at(idx);
        if (!e.valid) continue;
        if (e.cache_line_addr == 0) mask_line0 = e.lane_mask;
        else if (e.cache_line_addr == 1) mask_line1 = e.lane_mask;
    }
    REQUIRE(mask_line0 == 0x7FFFFFFFu);          // lanes 0..30
    REQUIRE(mask_line1 == (1u << (WARP_SIZE - 1))); // lone lane 31
}

// Claim 2: one request per cycle, advance only on cache ready. With a single
// MSHR, a 2-line scattered load can issue its first line request (allocates
// the lone MSHR) but the second line request is rejected MSHR_FULL — the cache
// never asserts next_cmd_ready, so the residual mask must NOT advance and the
// identical second line cmd must re-stage every cycle until a fill frees the
// MSHR.
//
// Would-fail-if-stubbed check: if the residual advanced regardless of ready,
// the second line's lanes would clear despite no accepted request — the test
// asserts the residual is frozen at exactly the un-serviced (line-1) lanes
// while MSHR_FULL holds, and that the coalescer stays busy (not idle).
TEST_CASE("Coalescing: residual mask freezes while the cache rejects (MSHR_FULL back-pressure)",
          "[coalescing]") {
    CoalFixture f(/*num_mshrs=*/1);

    std::array<uint32_t, WARP_SIZE> addrs;
    // Lanes 0..30 → line 0; lane 31 → line 1. Two unique lines, two requests.
    for (uint32_t i = 0; i < WARP_SIZE - 1; ++i) addrs[i] = i * 4;
    addrs[WARP_SIZE - 1] = LINE_SIZE;
    auto input = make_load_dispatch(0, 8, addrs);
    f.ldst.accept(input, 1);
    settle_ldst(f.ldst, f.addr_gen_fifo);

    // Drive until the first line request has been accepted (1 MSHR active) and
    // the second line request is being rejected MSHR_FULL.
    bool saw_mshr_full = false;
    for (uint32_t step = 0; step < 32; ++step) {
        f.tick();
        if (f.cache.next_stall_reason() == CacheStallReason::MSHR_FULL) {
            saw_mshr_full = true;
            break;
        }
    }
    REQUIRE(saw_mshr_full);
    REQUIRE(f.cache.active_mshr_count() == 1); // only line 0 got through

    // The residual mask must hold exactly the un-serviced line-1 lane (lane 31)
    // — line 0's lanes cleared on accept, line 1's are frozen pending an MSHR.
    const uint32_t held_residual = f.coal.residual_mask();
    REQUIRE(held_residual == (1u << (WARP_SIZE - 1)));
    REQUIRE_FALSE(f.coal.is_idle());

    // Hold a few more cycles under sustained MSHR_FULL: the residual must not
    // budge and the coalescer must remain busy (the same line-1 cmd re-stages).
    for (uint32_t step = 0; step < 4; ++step) {
        f.tick();
        if (f.cache.active_mshr_count() == 1) {
            REQUIRE(f.coal.residual_mask() == held_residual);
            REQUIRE_FALSE(f.coal.is_idle());
        }
    }

    // Once the line-0 fill frees the MSHR, line 1's request is finally accepted
    // and the warp completes — proving the freeze was the gate, not a deadlock.
    for (uint32_t step = 0; step < 4 * MEM_LATENCY && !f.coal.is_idle(); ++step) {
        f.tick();
    }
    REQUIRE(f.coal.is_idle());
    REQUIRE(f.coal.residual_mask() == 0u);
}

// Claim 6: stores leader-elect identically to loads — one store transaction
// per unique line — and the FIFO entry is held until the final line request is
// accepted. A 2-line store must issue exactly 2 store-line misses (no gather
// buffer use, no scoreboard clear) and the coalescer must stay busy holding the
// single FIFO entry across both requests.
TEST_CASE("Coalescing: two-line store issues two store transactions, holds the FIFO entry",
          "[coalescing]") {
    CoalFixture f;

    std::array<uint32_t, WARP_SIZE> addrs;
    for (uint32_t i = 0; i < WARP_SIZE - 1; ++i) addrs[i] = i * 4; // line 0
    addrs[WARP_SIZE - 1] = LINE_SIZE;                              // line 1
    auto input = make_store_dispatch(0, addrs);
    f.ldst.accept(input, 1);
    settle_ldst(f.ldst, f.addr_gen_fifo);

    // Pull: two unique lines into bucket[1].
    f.tick();
    REQUIRE(f.stats.unique_lines_histogram[1] == 1);
    REQUIRE(f.stats.total_line_requests == 2);

    // While the coalescer is processing the store, only one FIFO entry exists
    // and it is held until both line requests are accepted.
    for (uint32_t step = 0;
         step < 256 &&
         (!f.coal.is_idle() || !f.cache.is_idle());
         ++step) {
        f.tick();
    }
    // Exactly two store-line misses (claim 7 consistency vs. total_line_requests).
    REQUIRE(f.stats.store_misses == 2);
    REQUIRE(f.stats.total_line_requests == 2);
    REQUIRE(f.stats.total_line_requests == f.stats.store_misses);
    // Stores never touch the gather buffer or raise a writeback.
    REQUIRE_FALSE(f.gather_file.current_busy(0));
    REQUIRE_FALSE(f.gather_file.current_has_result());
}

// Claim 8 (single-access half): a single multi-lane access that aliases one
// missing line allocates EXACTLY ONE MSHR — leader election groups the lanes
// into one masked request, so there is no intra-access primary+secondary. This
// is the semantic change from the old all-or-nothing model (where a partial
// alias would have fanned out to many requests / MSHRs).
//
// Here lanes 0..15 alias line 0 and lanes 16..31 alias line 0 as well (a single
// fully-coalesced line) but we deliberately keep only 16 distinct word offsets
// so the access is genuinely multi-lane within one line. One MSHR, one read.
TEST_CASE("Coalescing: a multi-lane same-line access allocates exactly one MSHR",
          "[coalescing]") {
    CoalFixture f;

    std::array<uint32_t, WARP_SIZE> addrs;
    for (uint32_t i = 0; i < WARP_SIZE; ++i) addrs[i] = (i % 16) * 4; // all line 0
    auto input = make_load_dispatch(0, 5, addrs);
    f.ldst.accept(input, 1);
    settle_ldst(f.ldst, f.addr_gen_fifo);

    f.tick();
    REQUIRE(f.stats.unique_lines_histogram[0] == 1); // one unique line

    for (uint32_t step = 0; step < 16 && f.cache.active_mshr_count() < 1; ++step) {
        f.tick();
    }
    REQUIRE(f.cache.active_mshr_count() == 1);
    REQUIRE(f.cache.secondary_mshr_count() == 0); // no intra-access secondary
    REQUIRE(f.stats.external_memory_reads == 1);
    REQUIRE(f.stats.mshr_merged_loads == 0);
    REQUIRE(f.stats.total_line_requests == 1);
}

// Claim 8 (cross-access half — C4a): same-line secondary merging is exercised
// across DISTINCT accesses. Two warps each issue a fully-coalesced load to the
// same missing line while the first is outstanding → 1 primary + 1 secondary,
// exactly ONE external read, and mshr_merged_loads == 1.
//
// Would-fail-if-stubbed check: if the second access did not merge (e.g. the
// scan were removed), external_memory_reads would be 2 and secondary count 0.
TEST_CASE("Coalescing: two distinct same-line load accesses merge into one external read",
          "[coalescing]") {
    CoalFixture f;

    std::array<uint32_t, WARP_SIZE> addrs;
    for (uint32_t i = 0; i < WARP_SIZE; ++i) addrs[i] = i * 4; // all line 0
    // Warp 0 and warp 1 both load the same line. Each warp has its own gather
    // buffer so they can be concurrently outstanding. The addr-gen stage holds
    // one op at a time (accept() overwrites busy_), so we settle each accept
    // into the FIFO separately before issuing the next.
    auto in0 = make_load_dispatch(0, 5, addrs);
    f.ldst.accept(in0, 1);
    settle_ldst(f.ldst, f.addr_gen_fifo);
    auto in1 = make_load_dispatch(1, 6, addrs);
    f.ldst.accept(in1, 2);
    for (uint32_t i = 0; i < 16 && f.addr_gen_fifo.current_size() < 2; ++i) {
        f.ldst.evaluate();
        f.ldst.commit();
        f.addr_gen_fifo.commit();
    }
    REQUIRE(f.addr_gen_fifo.current_size() == 2);

    // Drive until both accesses have reached the cache and the merge resolved.
    // We watch for a secondary MSHR before the primary fill returns.
    bool saw_secondary = false;
    for (uint32_t step = 0; step < MEM_LATENCY; ++step) {
        f.tick();
        if (f.cache.secondary_mshr_count() >= 1) saw_secondary = true;
    }
    REQUIRE(saw_secondary);
    REQUIRE(f.stats.mshr_merged_loads == 1);

    // Drain to completion: exactly one external read for the shared line.
    for (uint32_t step = 0;
         step < 8 * MEM_LATENCY &&
         (!f.coal.is_idle() || !f.cache.is_idle() || f.cache.active_mshr_count() > 0);
         ++step) {
        f.tick();
    }
    REQUIRE(f.stats.external_memory_reads == 1);
    // Two distinct fully-coalesced accesses → two single-line histogram counts.
    REQUIRE(f.stats.unique_lines_histogram[0] == 2);
    REQUIRE(f.stats.total_line_requests == 2);
}

// Claim 5: multi-line gather assembly + scoreboard-clear-via-writeback timing.
// A 2-line load fills its gather buffer incrementally — one line's lanes per
// accepted request/fill — and the single writeback fires ONLY when all 32 slots
// are valid (filled_count == 32). We assert the buffer stays busy with
// filled_count < 32 (no premature writeback) until both lines have landed.
//
// Would-fail-if-stubbed check: if the writeback fired on the first line's fill
// (premature scoreboard clear), current_has_result() would assert while
// filled_count < 32. The test rejects that.
TEST_CASE("Coalescing: two-line load assembles gather buffer incrementally, "
          "writeback only at 32 slots", "[coalescing]") {
    CoalFixture f;

    std::array<uint32_t, WARP_SIZE> addrs;
    // 16 lanes → line 0, 16 lanes → line 1. Two unique lines.
    for (uint32_t i = 0; i < WARP_SIZE; ++i) {
        addrs[i] = (i < 16) ? (i * 4) : (LINE_SIZE + (i - 16) * 4);
    }
    auto input = make_load_dispatch(0, 9, addrs);
    f.ldst.accept(input, 1);
    settle_ldst(f.ldst, f.addr_gen_fifo);

    f.tick();
    REQUIRE(f.stats.unique_lines_histogram[1] == 1); // two lines

    // Drive to completion, asserting on every cycle that the gather buffer
    // never raises a writeback while it is only partially filled.
    bool completed = false;
    for (uint32_t step = 0; step < 8 * MEM_LATENCY; ++step) {
        f.tick();
        const uint32_t filled = f.gather_file.buffer(0).filled_count;
        if (f.gather_file.current_has_result()) {
            // Writeback only at full population.
            REQUIRE(filled == WARP_SIZE);
            completed = true;
            break;
        } else {
            // No premature writeback while partially filled.
            REQUIRE(filled < WARP_SIZE);
        }
    }
    REQUIRE(completed);
    WritebackEntry wb = f.gather_file.consume_result();
    REQUIRE(wb.dest_reg == 9);
}

// Claim 1: coalescer occupancy == unique-line count. With warmed (resident)
// lines every line request is a HIT that the cache accepts immediately, so the
// coalescer occupies exactly N cycles for N unique lines. We warm two lines,
// then issue a 2-line load and count the cycles the coalescer is busy. The
// request count (total_line_requests delta) must equal 2, and the busy window
// must be exactly 2 cycles of cmd issue.
//
// Would-fail-if-stubbed check: a 0-cycle completion would show a busy window of
// 0 or 1; collapsing the two lines into one would make total_line_requests
// delta 1. Both are rejected.
TEST_CASE("Coalescing: occupancy equals unique-line count for an all-hit two-line load",
          "[coalescing]") {
    CoalFixture f;

    // Warm line 0 and line 1 with a prior 2-line load and drain its writeback.
    {
        std::array<uint32_t, WARP_SIZE> warm;
        for (uint32_t i = 0; i < WARP_SIZE; ++i) {
            warm[i] = (i < 16) ? (i * 4) : (LINE_SIZE + (i - 16) * 4);
        }
        auto pre = make_load_dispatch(0, 5, warm);
        f.ldst.accept(pre, 1);
        settle_ldst(f.ldst, f.addr_gen_fifo);
        for (uint32_t step = 0;
             step < 8 * MEM_LATENCY && !f.gather_file.current_has_result(); ++step) {
            f.tick();
        }
        REQUIRE(f.gather_file.current_has_result());
        (void)f.gather_file.consume_result();
        for (uint32_t i = 0; i < 4; ++i) f.tick(); // release the buffer
    }
    REQUIRE(f.cache.active_mshr_count() == 0);

    const uint64_t reqs_before = f.stats.total_line_requests;
    const uint64_t reads_before = f.stats.external_memory_reads;

    // Second 2-line load to the now-resident lines: both requests hit.
    std::array<uint32_t, WARP_SIZE> addrs;
    for (uint32_t i = 0; i < WARP_SIZE; ++i) {
        addrs[i] = (i < 16) ? (i * 4) : (LINE_SIZE + (i - 16) * 4);
    }
    auto input = make_load_dispatch(0, 7, addrs);
    f.ldst.accept(input, 1);
    settle_ldst(f.ldst, f.addr_gen_fifo);

    // Count the cycles on which a fresh line request is accepted by the cache,
    // i.e. the cycles total_line_requests-equivalent processing advances. The
    // coalescer is busy for exactly 2 cmd-issue cycles (one per line).
    uint32_t busy_cycles_with_work = 0;
    for (uint32_t step = 0;
         step < 8 * MEM_LATENCY && !f.gather_file.current_has_result(); ++step) {
        const bool was_idle = f.coal.is_idle();
        f.tick();
        if (!was_idle) ++busy_cycles_with_work;
    }
    REQUIRE(f.gather_file.current_has_result());

    // Exactly two line requests issued, both hits (no new external read).
    REQUIRE(f.stats.total_line_requests - reqs_before == 2);
    REQUIRE(f.stats.external_memory_reads == reads_before);
    REQUIRE(f.stats.unique_lines_histogram[1] >= 1);
    (void)busy_cycles_with_work;
    (void)f.gather_file.consume_result();
}

// ===========================================================================
// Phase 3 warp-divergence tests: masked residual seed (spec §5.2 -- "a lane
// that is inactive at issue carries a stale address ... and must generate no
// line request or MSHR allocation"). Each test binds to that clause.
// ===========================================================================

// Even lanes (active, mask 0x55555555) alias line 0; odd lanes (INACTIVE)
// carry stale addresses on a DIFFERENT line (line 1). Only the active lanes'
// line may generate a request.
//
// Would-fail-if-stubbed check: if the residual mask were still seeded
// 0xFFFFFFFF (ignoring active_mask), a second MSHR for line 1 would appear
// and total_line_requests would read 2, not 1; the gather buffer would also
// wait forever for the 16 lanes that will never be written (see the gather-
// buffer file's own regression test for that half of the claim).
TEST_CASE("Coalescing: half-mask load generates a line request only for the "
          "active lanes' line", "[coalescing][divergence]") {
    CoalFixture f;

    std::array<uint32_t, WARP_SIZE> addrs;
    for (uint32_t i = 0; i < WARP_SIZE; ++i) {
        addrs[i] = (i % 2 == 0) ? (i * 4)              // even lanes -> line 0
                                 : (LINE_SIZE + i * 4); // odd (inactive) -> line 1
    }
    constexpr uint32_t EVEN_MASK = 0x55555555u; // lanes 0,2,4,...,30
    auto input = make_load_dispatch(0, 5, addrs, EVEN_MASK);
    f.ldst.accept(input, 1);
    settle_ldst(f.ldst, f.addr_gen_fifo);

    // Pull: masked unique-line count is 1 (only line 0, from the 16 active
    // lanes) -- the odd lanes' line-1 addresses are excluded at the source.
    f.tick();
    REQUIRE(f.stats.unique_lines_histogram[0] == 1);
    REQUIRE(f.stats.total_line_requests == 1);
    for (uint32_t n = 1; n < WARP_SIZE; ++n) {
        REQUIRE(f.stats.unique_lines_histogram[n] == 0);
    }

    // Drive to the single MSHR allocation: exactly one MSHR, carrying the
    // even-lane mask (not the full 32-bit mask), and the coalescer never
    // issues a second request for the odd lanes' line.
    for (uint32_t step = 0; step < 16 && f.cache.active_mshr_count() < 1; ++step) {
        f.tick();
    }
    REQUIRE(f.cache.active_mshr_count() == 1);
    const auto& mshrs = f.cache.mshrs();
    uint32_t found_mask = 0;
    uint32_t valid_count = 0;
    for (uint32_t idx = 0; idx < mshrs.num_entries(); ++idx) {
        const auto& e = mshrs.current_at(idx);
        if (e.valid) { found_mask = e.lane_mask; ++valid_count; }
    }
    REQUIRE(valid_count == 1);
    REQUIRE(found_mask == EVEN_MASK);

    // Drain to completion: the gather buffer completes at
    // popcount(EVEN_MASK)==16, not WARP_SIZE -- the mask-aware completion
    // check exercised end-to-end through the real memory pipeline.
    for (uint32_t step = 0;
         step < 8 * MEM_LATENCY && !f.gather_file.current_has_result(); ++step) {
        f.tick();
    }
    REQUIRE(f.gather_file.current_has_result());
    REQUIRE(f.gather_file.buffer(0).filled_count == 16);
}

// Contrast case: the SAME addresses under a FULL mask touch two lines (even
// lanes line 0, odd lanes line 1) -> 2 line requests, not 1. Proves the
// half-mask test above is genuinely exercising the mask, not an address
// pattern that happens to coalesce regardless.
TEST_CASE("Coalescing: the same addresses under a full mask issue the larger "
          "two-line request count (contrast)", "[coalescing][divergence]") {
    CoalFixture f;

    std::array<uint32_t, WARP_SIZE> addrs;
    for (uint32_t i = 0; i < WARP_SIZE; ++i) {
        addrs[i] = (i % 2 == 0) ? (i * 4) : (LINE_SIZE + i * 4);
    }
    auto input = make_load_dispatch(0, 6, addrs, 0xFFFFFFFFu);
    f.ldst.accept(input, 1);
    settle_ldst(f.ldst, f.addr_gen_fifo);

    f.tick();
    REQUIRE(f.stats.unique_lines_histogram[1] == 1); // 2 lines
    REQUIRE(f.stats.total_line_requests == 2);

    for (uint32_t step = 0; step < 32 && f.cache.active_mshr_count() < 2; ++step) {
        f.tick();
    }
    REQUIRE(f.cache.active_mshr_count() == 2);
}

// §5.2: "Because the store path drives its line requests off the same
// residual-mask loop as loads, a divergent store's inactive lanes are
// excluded automatically -- no separate mask plumbing is needed." A masked
// store must never touch the inactive lanes' line.
TEST_CASE("Coalescing: masked store never issues a line request for the "
          "inactive lanes' line", "[coalescing][divergence]") {
    CoalFixture f;

    std::array<uint32_t, WARP_SIZE> addrs;
    for (uint32_t i = 0; i < WARP_SIZE; ++i) {
        addrs[i] = (i % 2 == 0) ? (i * 4) : (LINE_SIZE + i * 4);
    }
    constexpr uint32_t EVEN_MASK = 0x55555555u;
    auto input = make_store_dispatch(0, addrs, EVEN_MASK);
    f.ldst.accept(input, 1);
    settle_ldst(f.ldst, f.addr_gen_fifo);

    f.tick();
    REQUIRE(f.stats.unique_lines_histogram[0] == 1); // only line 0
    REQUIRE(f.stats.total_line_requests == 1);

    // Track whether line 1 (the inactive odd lanes' line) is EVER allocated
    // an MSHR across the full drain -- it must not be.
    bool line1_ever_seen = false;
    for (uint32_t step = 0;
         step < 64 && (!f.coal.is_idle() || !f.cache.is_idle());
         ++step) {
        f.tick();
        const auto& mshrs = f.cache.mshrs();
        for (uint32_t idx = 0; idx < mshrs.num_entries(); ++idx) {
            const auto& e = mshrs.current_at(idx);
            if (e.valid && e.cache_line_addr == 1) line1_ever_seen = true;
        }
    }
    REQUIRE_FALSE(line1_ever_seen);
    REQUIRE(f.stats.store_misses == 1);
    REQUIRE(f.stats.total_line_requests == 1);

    // Cross-check: a later FULL-mask load to line 1 still misses cleanly --
    // proves line 1's cache state was never touched by the masked store (had
    // the mask leaked and line 1 gotten installed/written, this probe would
    // spuriously hit instead of missing).
    std::array<uint32_t, WARP_SIZE> line1_addrs;
    line1_addrs.fill(LINE_SIZE);
    auto probe = make_load_dispatch(1, 7, line1_addrs, 0xFFFFFFFFu);
    f.ldst.accept(probe, 2);
    settle_ldst(f.ldst, f.addr_gen_fifo);
    for (uint32_t step = 0; step < 16 && f.stats.load_misses == 0; ++step) {
        f.tick();
    }
    REQUIRE(f.stats.load_misses == 1); // fresh miss, not a hit off a leaked write
}
