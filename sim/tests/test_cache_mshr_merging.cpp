// Adversarial tests for same-line MSHR merging in the L1 cache.
//
// Covers spec §5.3.1 (Same-line merging, Secondary MSHR wake path, Line
// pinning), §5.3.2 (write-buffer cross-ref), and §5.4 (RAW correctness).
//
// These tests target the fill FSM, where `grant_fill_install` defers
// when the target set is pinned with a different tag.

#include "catch.hpp"
#include "gpu_sim/timing/cache.h"
#include "gpu_sim/timing/load_gather_buffer.h"
#include "gpu_sim/timing/memory_interface.h"
#include "gpu_sim/stats.h"

using namespace gpu_sim;

namespace {

constexpr uint32_t CACHE_SIZE = 4096;
constexpr uint32_t LINE_SIZE = 128;
constexpr uint32_t NUM_MSHRS = 4;
constexpr uint32_t WB_DEPTH = 4;
constexpr uint32_t NUM_WARPS = 4;
constexpr uint32_t MEM_LATENCY = 10;
constexpr uint32_t FULL_MASK = 0xFFFFFFFFu;
constexpr uint32_t NUM_SETS = CACHE_SIZE / LINE_SIZE;

struct MergeFixture {
    Stats stats;
    FixedLatencyMemory mem_if{MEM_LATENCY, stats};
    LoadGatherBufferFile gather_file{NUM_WARPS, stats};
    // The cross-stage memory response / write-ack RegFifos are TimingModel-
    // owned in production. The fixture owns local ones and commits them in
    // lockstep with mem_if's commit.
    RegFifo<MemoryResponse> mem_responses;
    RegFifo<MemoryResponse> mem_write_acks;
    L1Cache cache{CACHE_SIZE, LINE_SIZE, NUM_MSHRS, WB_DEPTH,
                  mem_if, gather_file, stats};

    MergeFixture() {
        mem_if.set_response_queues(&mem_responses, &mem_write_acks);
    }

    void commit_mem_fifos() {
        mem_responses.commit();
        mem_write_acks.commit();
    }

    void reset_mem_if() {
        mem_if.reset();
        mem_responses.reset();
        mem_write_acks.reset();
    }

    // commit() flips next_*_request_ → current_*_request_; the first
    // evaluate() drains current_ into in_flight_. Without this, a request
    // staged by process_load/process_store stays in next_ and never reaches
    // in_flight_, so no fill ever returns.
    //
    // An MSHR allocated by a preceding process_load/process_store lives in
    // next_entries_ until cache.commit(). tick_mem is the cycle boundary
    // after the issuing access, so commit the cache here too — this latches
    // the MSHR/write-buffer staging into the committed state that the fill
    // FSM's grant_fill_install reads. Idempotent after an explicit
    // cache.commit() at the same boundary.
    void tick_mem(uint32_t cycles) {
        cache.commit();
        mem_if.commit();
        commit_mem_fifos();
        for (uint32_t i = 0; i < cycles; ++i) {
            mem_if.evaluate();
            // Each iteration is one tick — commit() advances
            // PulseReg<PendingMemoryRequest> slots.
            mem_if.commit();
            commit_mem_fifos();
        }
    }

    void end_cycle() {
        cache.commit();
        gather_file.commit();
        commit_mem_fifos();
    }

    // claim is REGISTERED. Drive commit + evaluate so the claim is visible
    // to subsequent operations in the same test step.
    void claim(uint32_t warp_id, uint8_t dest_reg = 1) {
        gather_file.claim(warp_id,
                          gather_file.current_free_entry(warp_id).value_or(0),
                          dest_reg, /*pc=*/0, /*issue_cycle=*/0,
                          /*raw_instruction=*/0);
        gather_file.commit();
        gather_file.evaluate();
        // The claim's busy level is REGISTERED (§5.2.1): the flip after
        // evaluate() is what publishes it.
        gather_file.commit();
    }

    // ── Driving a multi-cycle attempt ──────────────────────────────────────
    // The cache accepts one command at a time; the array command rank grants
    // the lane<->line network L1_CLIENT_GRANT_LATENCY_CYCLES after the accept
    // and the effect lands N+3 (a gather) or N+4 (a write-through record)
    // cycles later. This fixture runs the degenerate one-beat network, so N
    // is 1.
    static constexpr uint32_t BEATS = 1;
    static constexpr uint32_t HIT_EFFECT_CYCLES =
        L1_CLIENT_GRANT_LATENCY_CYCLES + BEATS + L1_ARRAY_RESULT_TRAIL_CYCLES;
    static constexpr uint32_t STORE_EFFECT_CYCLES =
        L1_CLIENT_GRANT_LATENCY_CYCLES + BEATS + L1_STORE_RECORD_TRAIL_CYCLES;
    static constexpr uint32_t MISS_SETTLE_CYCLES = MEM_LATENCY + 40;

    // Set false to hold write-through records in the buffer.
    bool drain_writes = true;
    // Set false to leave completed writebacks standing in the gather file.
    bool consume_gather = true;

    void pump() {
        // Production sweep order: the gather file evaluates ahead of the cache
        // so its round-robin pick and x0 drop run every cycle and a same-cycle
        // FILL/HIT write observes a freshly-applied claim.
        gather_file.evaluate();
        cache.evaluate();
        mem_if.evaluate();
        if (drain_writes) cache.drain_write_buffer();
        cache.commit();
        mem_if.commit();
        gather_file.commit();
        commit_mem_fifos();
        if (consume_gather && gather_file.current_has_result()) {
            (void)gather_file.consume_result();
            gather_file.commit();
        }
    }

    void settle(uint32_t cycles) {
        for (uint32_t i = 0; i < cycles; ++i) pump();
    }

    // A miss disposition is registered with its verdict and the MSHR file acts
    // on it L1_ACT_LATENCY_CYCLES later, so the allocation reaches committed
    // state one cycle after that. Nothing about the file is observable before.
    void settle_alloc() {
        settle(L1_ACT_LATENCY_CYCLES + 1);
    }

    // Pump until `pred` holds (checked after each cycle). Returns false if the
    // budget ran out.
    template <typename Pred>
    bool run_until(Pred pred, uint32_t budget = MISS_SETTLE_CYCLES * 4) {
        for (uint32_t i = 0; i < budget; ++i) {
            if (pred()) return true;
            pump();
        }
        return pred();
    }

    // Present a command until the cache accepts it, pumping a cycle between
    // attempts, and latch the accepted disposition.
    template <typename Present>
    bool accept(Present present, uint32_t budget = 32) {
        for (uint32_t i = 0; i < budget; ++i) {
            if (present()) {
                end_cycle();
                return true;
            }
            pump();
        }
        return false;
    }

    bool accept_load(uint32_t addr, uint32_t warp_id,
                     const std::array<uint32_t, WARP_SIZE>& values,
                     uint64_t issue_cycle) {
        return accept([&] {
            return cache.process_load(addr, warp_id, FULL_MASK, values,
                                      issue_cycle, 0, 0);
        });
    }
    bool accept_store(uint32_t line_addr, uint32_t warp_id, uint64_t issue_cycle) {
        return accept([&] {
            return cache.process_store(line_addr, warp_id, issue_cycle, 0, 0);
        });
    }

    // Install `line` as a resident, unpinned line and retire its writeback.
    bool install_line(uint32_t line, uint32_t warp_id = 0, uint8_t dest_reg = 1) {
        std::array<uint32_t, WARP_SIZE> values{};
        claim(warp_id, dest_reg);
        if (!accept_load(line * LINE_SIZE, warp_id, values, 0)) return false;
        settle(MISS_SETTLE_CYCLES);
        return cache.is_idle();
    }
};

// Spec §5.3: a store miss either writes around or chains as a secondary, so a
// store never owns an external fetch and every chain primary in the file is a
// load. Scans the committed MSHR file.
bool all_primaries_are_loads(const L1Cache& cache) {
    const MSHRFile& file = cache.mshrs();
    for (uint32_t i = 0; i < file.num_entries(); ++i) {
        const MSHREntry& e = file.current_at(i);
        if (e.valid && !e.is_secondary && e.is_store) return false;
    }
    return true;
}

std::array<uint32_t, WARP_SIZE> make_results(uint32_t base = 0) {
    std::array<uint32_t, WARP_SIZE> r{};
    for (uint32_t i = 0; i < WARP_SIZE; ++i) {
        r[i] = base + i;
    }
    return r;
}

} // namespace

// ----------------------------------------------------------------------------
// Case 1: a store that finds a same-line fill in flight chains instead of
// writing around, and pushes its write-through at drain -- spec §5.3.1, §5.4.
//
// The chain guard is mandatory, not an optimization: writing around an
// in-flight fill would let the fill install a copy of the line that external
// memory produced before the store, leaving the resident line stale.
// ----------------------------------------------------------------------------
TEST_CASE("MSHR merging: a store onto an in-flight fill chains and writes through at drain",
          "[cache][mshr][merging]") {
    MergeFixture f;
    auto results = make_results(7000);
    f.drain_writes = false;
    f.consume_gather = false;

    // Load miss to line L=0: allocates the primary and submits exactly one
    // read. Only a load can start a chain (spec §5.3: chain primaries are
    // always loads).
    f.claim(/*warp=*/0, /*dest_reg=*/5);
    REQUIRE(f.accept_load(/*addr=*/0, /*warp=*/0, results, 1));
    REQUIRE(f.stats.load_misses == 1);
    f.settle_alloc();
    REQUIRE(f.cache.active_mshr_count() == 1);
    REQUIRE(all_primaries_are_loads(f.cache));

    // Store to the same line before the fill: chains as a secondary, does NOT
    // write around, and enqueues nothing yet -- the merge happens at drain.
    REQUIRE(f.accept_store(/*line_addr=*/0, /*warp=*/1, 2));
    // The file allocates at the disposition's act, L1_ACT_LATENCY_CYCLES past
    // the accept; the miss trace event is that cycle's pulse and stands for
    // exactly one cycle.
    f.settle(L1_ACT_LATENCY_CYCLES);
    REQUIRE(f.cache.current_last_miss_event().valid);
    REQUIRE(f.cache.current_last_miss_event().merged_secondary);
    REQUIRE(f.cache.current_last_miss_event().is_store);
    // One cycle later the allocation is committed and the file reads it.
    f.settle(1);
    REQUIRE(f.cache.active_mshr_count() == 2);
    REQUIRE(f.cache.secondary_mshr_count() == 1);
    REQUIRE(all_primaries_are_loads(f.cache));   // the store is not a primary
    REQUIRE(f.stats.external_memory_reads <= 1); // no second external read
    REQUIRE(f.stats.mshr_merged_stores == 1);
    REQUIRE(f.stats.write_around_store_misses == 0);
    REQUIRE(f.cache.write_buffer_size() == 0);

    // Drive to the install. The install extracts nothing: the primary's own
    // replay is what delivers its lanes, and the store secondary drains behind
    // it in chain order.
    REQUIRE(f.run_until([&] { return f.cache.current_last_fill_event().valid; }));
    REQUIRE_FALSE(f.cache.current_last_fill_event().is_store);
    REQUIRE(f.cache.current_last_fill_event().chain_length_at_fill == 2);
    REQUIRE(f.cache.write_buffer_size() == 0);

    REQUIRE(f.run_until([&] { return f.gather_file.current_has_result(); }));
    WritebackEntry wb = f.gather_file.consume_result();
    REQUIRE(wb.dest_reg == 5);
    REQUIRE(wb.values[0] == 7000);
    f.end_cycle();

    // The drain is where the store's write-through is enqueued.
    REQUIRE(f.run_until([&] { return f.cache.write_buffer_size() == 1; }));
    REQUIRE(f.stats.secondary_drain_cycles == 1);
    // After both retired, MSHR count is 0 and the chain pin is cleared.
    REQUIRE(f.run_until([&] { return f.cache.active_mshr_count() == 0; }));
    REQUIRE(f.cache.pinned_line_count() == 0);

    // The line is resident, so a subsequent load hits.
    f.claim(0, 6);
    auto r2 = make_results(9000);
    REQUIRE(f.accept_load(0, 0, r2, 3));
    REQUIRE(f.stats.load_hits == 1);
}

// ----------------------------------------------------------------------------
// Case 2: FIFO chain of three (load A -> store B -> load C) same line/warp.
// ----------------------------------------------------------------------------
TEST_CASE("MSHR merging: FIFO chain load-store-load drains in program order",
          "[cache][mshr][merging]") {
    MergeFixture f;
    auto results = make_results(1234);
    f.drain_writes = false;
    f.consume_gather = false;

    f.claim(0, 3);
    REQUIRE(f.accept_load(0, 0, results, 1));       // Load A (primary)
    REQUIRE(f.accept_store(0, 1, 2));               // Store B (secondary)
    f.claim(2, 4);
    REQUIRE(f.accept_load(0, 2, results, 3));       // Load C (secondary)

    f.settle_alloc();
    REQUIRE(f.stats.mshr_merged_loads == 1);
    f.settle_alloc();
    REQUIRE(f.stats.mshr_merged_stores == 1);
    REQUIRE(f.stats.write_around_store_misses == 0);
    f.settle_alloc();
    REQUIRE(f.cache.active_mshr_count() == 3);

    REQUIRE(f.run_until([&] { return f.cache.current_last_fill_event().valid; }));
    REQUIRE_FALSE(f.cache.current_last_fill_event().is_store);
    REQUIRE(f.cache.current_last_fill_event().chain_length_at_fill == 3);
    REQUIRE(f.cache.write_buffer_size() == 0);
    REQUIRE(f.stats.external_memory_reads == 1);

    // A's own replay comes first; it is the chain's first member.
    REQUIRE(f.run_until([&] { return f.gather_file.current_has_result(); }));
    WritebackEntry wbA = f.gather_file.consume_result();
    REQUIRE(wbA.warp_id == 0);
    REQUIRE(wbA.dest_reg == 3);
    f.end_cycle();

    // Store B is next in allocation = program order, and its write-through
    // record reaches the buffer BEFORE load C's lanes are written — the
    // ordering §5.4 promises for a store merging ahead of a younger same-line
    // load.
    REQUIRE(f.run_until([&] { return f.cache.write_buffer_size() == 1; }));
    REQUIRE_FALSE(f.gather_file.current_has_result());

    REQUIRE(f.run_until([&] { return f.gather_file.current_has_result(); }));
    REQUIRE(f.stats.secondary_drain_cycles == 2);
    WritebackEntry wbC = f.gather_file.consume_result();
    REQUIRE(wbC.warp_id == 2);
    REQUIRE(wbC.dest_reg == 4);
    f.end_cycle();
    REQUIRE(f.cache.active_mshr_count() == 0);

    // Drain store B's write-through so the cache goes idle.
    f.drain_writes = true;
    REQUIRE(f.run_until([&] { return f.cache.is_idle(); }));

    // The chain pin cleared with the last secondary: a miss to a different tag
    // mapping to set 0 must not see a LINE_PINNED stall.
    const uint32_t conflict_line = NUM_SETS; // different tag, same set 0
    f.claim(3, 7);
    REQUIRE(f.accept_load(conflict_line * LINE_SIZE, 3, results, 10));
    REQUIRE(f.cache.next_stall_reason() != CacheStallReason::LINE_PINNED);
}

// ----------------------------------------------------------------------------
// Case 3: Cross-warp same-line merging.
// ----------------------------------------------------------------------------
TEST_CASE("MSHR merging: cross-warp same-line loads share one external read",
          "[cache][mshr][merging]") {
    MergeFixture f;
    auto r0 = make_results(100);
    auto r1 = make_results(200);
    f.consume_gather = false;

    f.claim(0, 4);
    REQUIRE(f.accept_load(0, 0, r0, 1));
    f.claim(1, 9);
    REQUIRE(f.accept_load(0, 1, r1, 2));

    f.settle_alloc();
    REQUIRE(f.stats.mshr_merged_loads == 1);
    f.settle_alloc();
    REQUIRE(f.cache.active_mshr_count() == 2);

    // The primary replays first, then the secondary drains behind it.
    REQUIRE(f.run_until([&] { return f.gather_file.current_has_result(); }));
    WritebackEntry wb0 = f.gather_file.consume_result();
    REQUIRE(wb0.warp_id == 0);
    REQUIRE(wb0.dest_reg == 4);
    REQUIRE(wb0.values[5] == 105);
    f.end_cycle();

    REQUIRE(f.run_until([&] { return f.gather_file.current_has_result(); }));
    WritebackEntry wb1 = f.gather_file.consume_result();
    REQUIRE(wb1.warp_id == 1);
    REQUIRE(wb1.dest_reg == 9);
    REQUIRE(wb1.values[5] == 205);
    f.end_cycle();
    REQUIRE(f.run_until([&] { return f.cache.active_mshr_count() == 0; }));
    REQUIRE(f.stats.external_memory_reads == 1);
}

// ----------------------------------------------------------------------------
// Case 4: Same-set different-tag pinning -- spec §5.3.1 Line pinning.
// ----------------------------------------------------------------------------
TEST_CASE("MSHR merging: different-tag miss into pinned set stalls LINE_PINNED",
          "[cache][mshr][merging][pinning]") {
    MergeFixture f;
    auto r = make_results();
    f.consume_gather = false;

    // Build a chain on line L=0: primary load + secondary load.
    f.claim(0, 1);
    REQUIRE(f.accept_load(0, 0, r, 1));
    f.claim(1, 2);
    REQUIRE(f.accept_load(0, 1, r, 2));

    // Drive to the install: the pin is set off the install's grant and holds
    // until the whole chain has drained.
    REQUIRE(f.run_until([&] { return f.cache.pinned_line_count() == 1; }));

    // Before the chain finishes draining, inject a different-tag miss to set 0.
    uint32_t conflict_line = NUM_SETS; // same set, different tag
    auto misses_before = f.stats.load_misses;
    auto cache_misses_before = f.stats.cache_misses;
    auto pin_stalls_before = f.stats.line_pin_stall_cycles;

    f.claim(2, 3);
    REQUIRE_FALSE(f.cache.process_load(conflict_line * LINE_SIZE, 2, FULL_MASK,
                                       r, 3, 0, 0));
    REQUIRE(f.cache.next_stall_reason() == CacheStallReason::LINE_PINNED);
    REQUIRE(f.stats.line_pin_stall_cycles == pin_stalls_before + 1);
    // Rejection path: load_misses and cache_misses must NOT increment.
    REQUIRE(f.stats.load_misses == misses_before);
    REQUIRE(f.stats.cache_misses == cache_misses_before);

    // Drain the chain -> pin clears.
    f.consume_gather = true;
    REQUIRE(f.run_until([&] { return f.cache.pinned_line_count() == 0; }));

    // Now the conflicting request can proceed, on a fresh warp (warp 2's
    // buffer is still held by the rejected request's claim).
    f.claim(3, 4);
    REQUIRE(f.accept_load(conflict_line * LINE_SIZE, 3, r, 4));
    REQUIRE(f.stats.load_misses == misses_before + 1);
    REQUIRE(f.cache.next_stall_reason() != CacheStallReason::LINE_PINNED);
}

// ----------------------------------------------------------------------------
// Case 5: In-flight primary fill vs. pinned line on same set.
//         Regression test: the install must DEFER rather than evict.
// ----------------------------------------------------------------------------
TEST_CASE("MSHR merging: a fill defers when its target set is pinned by another line",
          "[cache][mshr][merging][pinning][regression]") {
    MergeFixture f;
    auto r = make_results(5000);
    f.drain_writes = false;
    f.consume_gather = true;

    // A resident line on set 2 to store into, and a saturated write buffer.
    // A store secondary that cannot drain holds its chain -- and therefore its
    // chain pin -- for as long as the buffer stays full, which is what opens a
    // deterministic window for the second fill to arbitrate against the pin.
    REQUIRE(f.install_line(2, /*warp_id=*/0));
    for (uint32_t i = 0; i < WB_DEPTH; ++i) {
        REQUIRE(f.accept_store(2, 0, 100 + i));
    }
    f.settle(MergeFixture::STORE_EFFECT_CYCLES);
    REQUIRE(f.cache.write_buffer_size() == WB_DEPTH);

    // Chain on line L=0 (set 0): a load primary and a store secondary.
    f.claim(1, 2);
    REQUIRE(f.accept_load(0, 1, r, 1));
    REQUIRE(f.accept_store(0, 1, 2));
    f.settle_alloc();
    REQUIRE(f.cache.secondary_mshr_count() == 1);

    // P2: load miss on line L' (different tag, same set 0). Allocated BEFORE
    // L's install, so set 0 is not yet valid or pinned and P2 becomes its own
    // primary rather than joining L's chain.
    const uint32_t Lprime_line = NUM_SETS;
    f.claim(2, 3);
    REQUIRE(f.accept_load(Lprime_line * LINE_SIZE, 2, r, 3));
    f.settle_alloc();
    REQUIRE(f.cache.active_mshr_count() == 3);

    // L installs and pins set 0; its store secondary cannot drain, so the pin
    // holds. L' 's fill must then be DEFERRED: installing it would evict a
    // line whose own chain has yet to finish reading it.
    REQUIRE(f.run_until([&] { return f.cache.pinned_line_count() == 1; }));
    const uint64_t pin_stalls_before = f.stats.line_pin_stall_cycles;
    REQUIRE(f.run_until([&] {
        return f.cache.current_pending_fill().valid &&
               f.stats.line_pin_stall_cycles > pin_stalls_before;
    }));
    REQUIRE(f.cache.current_last_fill_event().deferred);
    // The deferral holds indefinitely, not for a bounded window.
    f.settle(16);
    REQUIRE(f.cache.current_pending_fill().valid);
    REQUIRE(f.cache.pinned_line_count() == 1);

    // Once the write buffer drains, the store secondary retires, the pin
    // clears and the deferred install runs.
    f.drain_writes = true;
    REQUIRE(f.run_until([&] { return f.cache.is_idle(); }));
    REQUIRE_FALSE(f.cache.current_pending_fill().valid);

    // L' is now installed on set 0. Re-reading it hits, and no fetch was
    // duplicated by the deferral.
    const uint64_t reads_after_fills = f.stats.external_memory_reads;
    f.claim(0, 5);
    auto r2 = make_results();
    REQUIRE(f.accept_load(Lprime_line * LINE_SIZE, 0, r2, 10));
    REQUIRE(f.stats.load_hits >= 1);
    REQUIRE(f.stats.external_memory_reads == reads_after_fills);
}

// ----------------------------------------------------------------------------
// Case 6: Write-buffer full backpressure on secondary store drain.
//         Spec §5.3.2: write-buffer-full stalls apply to secondary drains; a
//         stalled secondary drain keeps its line pinned.
// ----------------------------------------------------------------------------
TEST_CASE("MSHR merging: secondary-store drain stalls on write-buffer full",
          "[cache][mshr][merging][writebuffer]") {
    MergeFixture f;
    auto r = make_results();
    f.drain_writes = false;

    REQUIRE(f.install_line(0));

    // Saturate the write buffer with hit stores. A load primary's install
    // queues no write-through of its own (spec §5.3.1 *Load miss fill path*),
    // so the buffer must already be full for the secondary's drain to be
    // refused.
    for (uint32_t i = 0; i < WB_DEPTH; ++i) {
        REQUIRE(f.accept_store(0, 0, 2 + i));
    }
    f.settle(MergeFixture::STORE_EFFECT_CYCLES);
    REQUIRE(f.cache.write_buffer_size() == WB_DEPTH);

    // Load-miss primary on a new line (set 1), then a same-line store, which
    // chains as a secondary rather than writing around (spec §5.3) and so
    // cannot be refused on write-buffer depth at allocation.
    f.claim(1, /*dest_reg=*/9);
    REQUIRE(f.accept_load(1 * LINE_SIZE, 1, r, 20));
    REQUIRE(f.accept_store(1, 0, 21));
    f.settle_alloc();
    REQUIRE(f.stats.mshr_merged_stores == 1);
    REQUIRE(f.stats.write_around_store_misses == 0);

    // The primary installs, pins the line and replays; the store secondary
    // then wants to drain but the write buffer is full, so it stalls in place
    // and the pin stays.
    f.consume_gather = true;
    REQUIRE(f.run_until([&] {
        return f.cache.secondary_mshr_count() == 1 && f.cache.pinned_line_count() == 1 &&
               f.cache.active_mshr_count() == 1;
    }));
    const uint64_t drains_before = f.stats.secondary_drain_cycles;
    f.settle(16);
    REQUIRE(f.stats.secondary_drain_cycles == drains_before);
    f.settle_alloc();
    REQUIRE(f.cache.active_mshr_count() == 1);
    REQUIRE(f.cache.pinned_line_count() == 1);
    REQUIRE(f.cache.write_buffer_size() == WB_DEPTH);

    // Free one slot: the secondary drains, its record lands, and the pin
    // clears with the chain's last member.
    f.cache.drain_write_buffer();
    f.cache.commit();
    f.mem_if.commit();
    f.commit_mem_fifos();
    REQUIRE(f.cache.write_buffer_size() == WB_DEPTH - 1);

    REQUIRE(f.run_until([&] { return f.stats.secondary_drain_cycles == drains_before + 1; }));
    REQUIRE(f.run_until([&] { return f.cache.active_mshr_count() == 0; }));
    REQUIRE(f.run_until([&] { return f.cache.write_buffer_size() == WB_DEPTH; }));
    REQUIRE(f.cache.pinned_line_count() == 0);
}

// ----------------------------------------------------------------------------
// Case 7: Network arbitration -- a fill install and a chain drain never share
//         the lane<->line network, and the priority is applied at the array
//         command rank's load (spec §5.3, FILL > secondary drain > HIT).
// ----------------------------------------------------------------------------
TEST_CASE("MSHR merging: a fill install and a chain drain never share the network",
          "[cache][mshr][merging][port]") {
    MergeFixture f;
    auto rA = make_results(0);
    auto rB = make_results(1000);
    f.consume_gather = false;

    // Chain for line 0: primary load (warp 0) + secondary load (warp 1), and
    // an independent primary on a different line (set 1) whose install
    // competes with the chain's drains for the network.
    f.claim(0, 1);
    REQUIRE(f.accept_load(0, 0, rA, 1));
    f.claim(1, 2);
    REQUIRE(f.accept_load(0, 1, rA, 2));
    f.claim(2, 3);
    REQUIRE(f.accept_load(LINE_SIZE, 2, rB, 3));

    f.settle_alloc();
    REQUIRE(f.cache.active_mshr_count() == 3);

    const uint64_t busy_before = f.stats.line_port_busy_cycles;
    // Retire each writeback as it appears so every warp's buffer is observed.
    std::array<bool, 3> seen{};
    REQUIRE(f.run_until([&] {
        if (f.gather_file.current_has_result()) {
            WritebackEntry wb = f.gather_file.consume_result();
            REQUIRE(wb.warp_id < 3);
            seen[wb.warp_id] = true;
            f.end_cycle();
        }
        return seen[0] && seen[1] && seen[2];
    }));
    REQUIRE(f.run_until([&] { return f.cache.is_idle(); }));

    // Two external reads, and exactly five lane<->line operations charged: the
    // two installs, the two primaries' replays and the one secondary's drain.
    // A network that let an install and a drain overlap would charge fewer.
    REQUIRE(f.stats.external_memory_reads == 2);
    REQUIRE(f.stats.line_port_busy_cycles - busy_before == 5 * MergeFixture::BEATS);
}

// ----------------------------------------------------------------------------
// Case 8: MSHR exhaustion via secondaries -- one external read, 3 merged.
// ----------------------------------------------------------------------------
TEST_CASE("MSHR merging: exhaustion via 4 same-line misses stalls a new line",
          "[cache][mshr][merging][exhaustion]") {
    MergeFixture f;
    auto r = make_results();
    f.consume_gather = false;

    // 4 same-line loads across 4 warps: 1 primary + 3 secondaries.
    for (uint32_t w = 0; w < NUM_MSHRS; ++w) {
        f.claim(w, static_cast<uint8_t>(w + 1));
        REQUIRE(f.accept_load(0, w, r, 1 + w));
    }
    f.settle_alloc();
    REQUIRE(f.stats.mshr_merged_loads == 3);
    REQUIRE(f.cache.active_mshr_count() == NUM_MSHRS);

    // A 5th miss to ANY line stalls MSHR_FULL. Wait out the last allocate's
    // client-face cadence so the refusal is the MSHR file's.
    f.settle(L1_CLIENT_ALLOC_CADENCE_CYCLES - 1);
    auto stalls_before = f.stats.mshr_stall_cycles;
    auto misses_before = f.stats.load_misses;
    REQUIRE_FALSE(f.cache.process_load(2 * LINE_SIZE, 0, FULL_MASK, r, 10, 0, 0));
    REQUIRE(f.cache.next_stall_reason() == CacheStallReason::MSHR_FULL);
    REQUIRE(f.stats.mshr_stall_cycles == stalls_before + 1);
    // Rejection must NOT bump load_misses: the miss counter only advances on
    // accepted requests, otherwise a single miss waiting N cycles for a free
    // MSHR would be counted N+1 times.
    REQUIRE(f.stats.load_misses == misses_before);

    // Drain the chain: every entry is released at its own drain's grant.
    f.consume_gather = true;
    REQUIRE(f.run_until([&] { return f.cache.active_mshr_count() == 0; }));
    REQUIRE(f.stats.external_memory_reads == 1);

    // Now a new primary on a different line allocates and fetches.
    f.claim(0, 10);
    auto reads_before = f.stats.external_memory_reads;
    REQUIRE(f.accept_load(2 * LINE_SIZE, 0, r, 20));
    f.settle(4);
    REQUIRE(f.stats.external_memory_reads == reads_before + 1);
}

// ----------------------------------------------------------------------------
// Case 9: Reset clears chain state.
// ----------------------------------------------------------------------------
TEST_CASE("MSHR merging: reset() clears pinned tags, MSHRs, and port state",
          "[cache][mshr][merging][reset]") {
    MergeFixture f;
    auto r = make_results();
    f.consume_gather = false;

    // Build a chain: primary + 2 secondaries on line 0.
    f.claim(0, 1);
    REQUIRE(f.accept_load(0, 0, r, 1));
    f.claim(1, 2);
    REQUIRE(f.accept_load(0, 1, r, 2));
    f.claim(2, 3);
    REQUIRE(f.accept_load(0, 2, r, 3));
    f.settle_alloc();
    REQUIRE(f.cache.active_mshr_count() == 3);
    REQUIRE(f.cache.write_buffer_size() == 0);

    // Advance to the install so the pin and an in-flight replay exist, then
    // reset out from under them.
    REQUIRE(f.run_until([&] { return f.cache.pinned_line_count() == 1; }));
    f.cache.reset();
    f.reset_mem_if();
    f.gather_file.reset();

    // Post-reset: no MSHRs valid, no write buffer entries, no pending fill.
    REQUIRE(f.cache.active_mshr_count() == 0);
    REQUIRE(f.cache.write_buffer_size() == 0);
    REQUIRE_FALSE(f.cache.current_pending_fill().valid);
    REQUIRE(f.cache.pinned_line_count() == 0);
    REQUIRE(f.cache.is_idle());

    // A fresh miss to the previously-pinned line allocates as a new primary
    // (no stale pin, not a secondary).
    f.claim(0, 1);
    REQUIRE(f.accept_load(0, 0, r, 1));
    REQUIRE_FALSE(f.cache.current_last_miss_event().merged_secondary);
    f.settle_alloc();
    REQUIRE(f.cache.active_mshr_count() == 1);
    f.settle(4);
    REQUIRE(f.stats.external_memory_reads >= 1);
}

// ----------------------------------------------------------------------------
// Case 10: Secondary-load scoreboard/writeback end-to-end.
//          Two different warps load the same line with different dest regs;
//          both must produce distinct writebacks carrying the correct rd.
// ----------------------------------------------------------------------------
TEST_CASE("MSHR merging: primary and secondary loads produce distinct writebacks",
          "[cache][mshr][merging][writeback]") {
    MergeFixture f;
    auto r = make_results(4242);
    f.consume_gather = false;

    // Warp A (primary) dest_reg 11, warp B (secondary) dest_reg 22.
    f.claim(0, 11);
    REQUIRE(f.accept_load(0, 0, r, 1));
    f.claim(1, 22);
    REQUIRE(f.accept_load(0, 1, r, 2));

    REQUIRE(f.run_until([&] { return f.gather_file.current_has_result(); }));
    WritebackEntry wbA = f.gather_file.consume_result();
    REQUIRE(wbA.valid);
    REQUIRE(wbA.warp_id == 0);
    REQUIRE(wbA.dest_reg == 11);
    REQUIRE(wbA.values[0] == 4242);
    REQUIRE(wbA.values[31] == 4242 + 31);
    REQUIRE(wbA.source_unit == ExecUnit::LDST);
    f.end_cycle();

    REQUIRE(f.run_until([&] { return f.gather_file.current_has_result(); }));
    WritebackEntry wbB = f.gather_file.consume_result();
    REQUIRE(wbB.valid);
    REQUIRE(wbB.warp_id == 1);
    REQUIRE(wbB.dest_reg == 22);
    REQUIRE(wbB.values[0] == 4242);
    REQUIRE(wbB.source_unit == ExecUnit::LDST);

    // Both writebacks carry correct rd -> consumer (scoreboard) will clear
    // the per-warp pending bit on its rd correctly.
    REQUIRE(wbA.dest_reg != wbB.dest_reg);
    REQUIRE(wbA.warp_id != wbB.warp_id);
}

// ----------------------------------------------------------------------------
// Case 11: Same-warp store->load RAW timing under write-around -- spec §5.3.2,
//          §5.4. The store is written around, so nothing about the load is
//          covered by MSHR merging: the read-ordering screen holds the load's
//          external read off the port for as long as the write sits in the
//          buffer, and the load then pays the full external fill latency.
//
//          The writeback must not be observable on any cycle before the fill
//          lands, even though the functional model already holds the value in
//          `results` at issue time.
// ----------------------------------------------------------------------------
TEST_CASE("MSHR merging: a written-around store holds a same-line load, which then "
          "pays the full fill latency",
          "[cache][mshr][merging][timing][raw]") {
    MergeFixture f;
    auto load_results = make_results(5000);
    f.drain_writes = false;
    f.consume_gather = false;

    // The store misses and is written around -- no MSHR, no fetch, nothing
    // installed. Its bytes are queued in the write buffer.
    REQUIRE(f.accept_store(/*line_addr=*/0, /*warp=*/0, /*issue_cycle=*/1));
    REQUIRE(f.stats.write_around_store_misses == 1);
    REQUIRE(f.cache.active_mshr_count() == 0);
    REQUIRE(f.stats.external_memory_reads == 0);
    f.settle(MergeFixture::STORE_EFFECT_CYCLES);
    REQUIRE(f.cache.write_buffer_size() == 1);

    // The same-line load is accepted -- the screen sits on the queued READ, in
    // the transport -- but its external read is ineligible for the whole time
    // that write is buffered, so no fill can land and no writeback can appear.
    constexpr uint32_t kHoldCycles = 6;
    f.claim(/*warp=*/0, /*dest_reg=*/7);
    REQUIRE(f.accept_load(/*addr=*/0, /*warp=*/0, load_results, 2));
    REQUIRE(f.stats.load_misses == 1);
    f.settle_alloc();
    REQUIRE(f.cache.active_mshr_count() == 1);
    for (uint32_t k = 0; k < kHoldCycles; ++k) {
        f.pump();
        REQUIRE(f.stats.external_memory_reads == 0);
        REQUIRE_FALSE(f.gather_file.current_has_result());
        REQUIRE_FALSE(f.cache.current_last_fill_event().valid);
    }
    // One warm-up cycle while the verdict is computed, then a hold on every
    // cycle the matching write is still buffered.
    REQUIRE(f.stats.read_screen_hold_cycles >= kHoldCycles - 1);

    // Drain the write. Only once the entry has left the committed buffer does
    // the read become eligible, which puts the write a whole cycle ahead of it
    // at the port (spec §5.3.2).
    f.drain_writes = true;
    REQUIRE(f.run_until([&] { return f.stats.external_memory_reads == 1; }));
    REQUIRE(f.cache.write_buffer_size() == 0);
    REQUIRE(f.stats.external_memory_writes == 1);
    const uint64_t holds = f.stats.read_screen_hold_cycles;

    // The fill is still in flight for the backend's whole latency: no fill
    // event and no writeback on any cycle before it lands.
    for (uint32_t k = 0; k < MEM_LATENCY; ++k) {
        f.pump();
        REQUIRE_FALSE(f.gather_file.current_has_result());
        REQUIRE(f.cache.active_mshr_count() == 1);
    }
    REQUIRE(f.stats.read_screen_hold_cycles == holds);  // no further holds

    REQUIRE(f.run_until([&] { return f.gather_file.current_has_result(); }));
    REQUIRE_FALSE(f.cache.current_last_fill_event().is_store);
    WritebackEntry wb = f.gather_file.consume_result();
    REQUIRE(wb.warp_id == 0);
    REQUIRE(wb.dest_reg == 7);
    REQUIRE(wb.values[0] == 5000);
    REQUIRE(wb.values[31] == 5000 + 31);
    f.end_cycle();
    REQUIRE(f.run_until([&] { return f.cache.active_mshr_count() == 0; }));
    REQUIRE(f.stats.external_memory_reads == 1);
}

// ----------------------------------------------------------------------------
// Case 12: Arbitration edge -- a drain holding the lane<->line network refuses
//          a client act bidding for it. Spec §5.3 "Port model": FILL >
//          secondary drain > HIT, applied at the array command rank's load, so
//          a client command whose act reaches the rank while a drain owns the
//          network waits in place and re-bids.
//
//          Self-check: if the act's line_port_free() gate were removed, the
//          hit's grant would land inside the drain's occupancy and
//          line_port_wait_cmd_cycles would stay at zero.
// ----------------------------------------------------------------------------
TEST_CASE("MSHR merging: a hit alongside a draining chain lands atomically",
          "[cache][mshr][merging][port]") {
    // Spec §5.3 "Port model": FILL > secondary drain > HIT is applied at the
    // array command rank's load, so a client command whose act reaches the
    // rank while the network is occupied waits in place and re-bids. What that
    // must never do is lose or split a delivery: the hit's own 32 lanes still
    // land atomically, and every chain member still gets its data.
    // (The refusal itself is pinned cycle-exactly in test_line_port_beats.cpp,
    // where the network runs at its architectural four-beat width.)
    MergeFixture f;
    auto r = make_results(3000);

    // Pre-install a DIFFERENT line L1 (set 1) so a later load to it hits, and
    // retire its writeback so warp 0's buffer is free for the hit below.
    REQUIRE(f.install_line(1, /*warp_id=*/0, /*dest_reg=*/9));
    f.consume_gather = false;

    // A primary + two-secondary load chain on line L0 (set 0) across the other
    // warps, so the network is busy with back-to-back drains.
    f.claim(1, 4);
    REQUIRE(f.accept_load(0, 1, r, 2));
    f.claim(2, 5);
    REQUIRE(f.accept_load(0, 2, r, 3));
    f.claim(3, 6);
    REQUIRE(f.accept_load(0, 3, r, 4));
    f.settle_alloc();
    REQUIRE(f.cache.active_mshr_count() == 3);

    // Present a hit to L1 on warp 0 while the chain is draining.
    f.claim(0, 7);
    auto r_hit2 = make_results(9000);
    bool hit_taken = false;
    REQUIRE(f.run_until([&] {
        if (!hit_taken && f.cache.pinned_line_count() == 1) {
            hit_taken = f.cache.process_load(LINE_SIZE, 0, FULL_MASK, r_hit2, 99, 0, 0);
            if (hit_taken) f.end_cycle();
        }
        return hit_taken;
    }));
    REQUIRE(f.stats.load_hits == 1);

    // Every buffer gets its data, whole: the act re-bids until it wins.
    std::array<bool, 4> seen{};
    REQUIRE(f.run_until([&] {
        if (f.gather_file.current_has_result()) {
            WritebackEntry wb = f.gather_file.consume_result();
            seen[wb.warp_id] = true;
            if (wb.warp_id == 0) {
                REQUIRE(wb.dest_reg == 7);
                REQUIRE(wb.values[0] == 9000);
                REQUIRE(wb.values[31] == 9031);
            }
            f.end_cycle();
        }
        return seen[0] && seen[1] && seen[2] && seen[3];
    }));
    REQUIRE(f.run_until([&] { return f.cache.is_idle(); }));
}

// ----------------------------------------------------------------------------
// Case 13: Companion to Case 6 -- the secondary-store drain's write-buffer-full
//          stall unblocks through the NATURAL drain path (write-buffer entries
//          draining to external memory across ordinary cycles) rather than a
//          test-scope call. During the stall window `secondary_drain_cycles`
//          does not increment, the pin stays set and the MSHR stays allocated;
//          once the buffer naturally drains, the secondary proceeds.
// ----------------------------------------------------------------------------
TEST_CASE("MSHR merging: secondary-store drain WB-full stall unblocks via natural drain",
          "[cache][mshr][merging][writebuffer]") {
    MergeFixture f;
    auto r = make_results();
    f.drain_writes = false;

    REQUIRE(f.install_line(0));

    for (uint32_t i = 0; i < WB_DEPTH; ++i) {
        REQUIRE(f.accept_store(0, 0, 2 + i));
    }
    f.settle(MergeFixture::STORE_EFFECT_CYCLES);
    REQUIRE(f.cache.write_buffer_size() == WB_DEPTH);

    // Load-miss primary on a new line on set 1 + a same-line store, which
    // chains as a secondary rather than writing around (spec §5.3).
    f.claim(1, /*dest_reg=*/9);
    REQUIRE(f.accept_load(1 * LINE_SIZE, 1, r, 20));
    REQUIRE(f.accept_store(1, 0, 21));
    f.settle_alloc();
    REQUIRE(f.stats.mshr_merged_stores == 1);

    // The primary installs and pins; the secondary stalls on the full buffer.
    REQUIRE(f.run_until([&] {
        return f.cache.pinned_line_count() == 1 && f.cache.active_mshr_count() == 1;
    }));
    const uint64_t drains_before = f.stats.secondary_drain_cycles;
    f.settle(16);
    REQUIRE(f.stats.secondary_drain_cycles == drains_before); // stalled
    REQUIRE(f.cache.active_mshr_count() == 1);                // still pending
    REQUIRE(f.cache.pinned_line_count() == 1);                // pin intact
    REQUIRE(f.cache.write_buffer_size() == WB_DEPTH);

    // Natural drain path: every cycle of the production sweep calls
    // drain_write_buffer() after mem_if.evaluate(). Turning it back on frees
    // one slot per cycle and the secondary drains as soon as one is free.
    f.drain_writes = true;
    REQUIRE(f.run_until([&] { return f.stats.secondary_drain_cycles == drains_before + 1; }));
    REQUIRE(f.run_until([&] { return f.cache.active_mshr_count() == 0; }));
    REQUIRE(f.run_until([&] { return f.cache.pinned_line_count() == 0; }));
    REQUIRE(f.cache.write_buffer_size() <= WB_DEPTH);
}

// ----------------------------------------------------------------------------
// Case 14: Direct MSHRFile tests.
//          The MSHR file is double-buffered: allocate/free mutate
//          next_entries_, readers scan current_entries_, commit() flips.
// ----------------------------------------------------------------------------
TEST_CASE("MSHRFile: a slot freed this cycle is not reusable until next cycle",
          "[cache][mshr]") {
    MSHRFile mshrs(2);
    MSHREntry e;
    e.cache_line_addr = 100;

    int i0 = mshrs.allocate(e);
    REQUIRE(i0 == 0);
    mshrs.commit();
    REQUIRE(mshrs.has_active());

    // Free slot 0 this cycle (clears next_entries_[0]).
    mshrs.seed_next();
    mshrs.free(0);
    // allocate() scans current_entries_, where slot 0 still reads valid — so
    // a same-cycle allocation must NOT reuse slot 0.
    int i1 = mshrs.allocate(e);
    REQUIRE(i1 == 1);
    mshrs.commit();

    // Next cycle: slot 0's free is committed, so it is now reusable.
    mshrs.seed_next();
    REQUIRE(mshrs.has_free());
    int i2 = mshrs.allocate(e);
    REQUIRE(i2 == 0);
}

TEST_CASE("MSHRFile: a chain tail freed this cycle stays visible until commit",
          "[cache][mshr]") {
    MSHRFile mshrs(3);
    MSHREntry p;
    p.cache_line_addr = 50;

    int pi = mshrs.allocate(p);
    REQUIRE(pi == 0);
    mshrs.commit();
    REQUIRE(mshrs.find_chain_tail(50) == 0);

    // Free the primary this cycle.
    mshrs.seed_next();
    mshrs.free(0);
    // find_chain_tail scans current_entries_ — the just-freed primary is
    // still a valid chain tail this cycle. (The universal fill-conflict retry
    // is what keeps this from being a hazard: no command reaches
    // find_chain_tail in a cycle a primary is freed.)
    REQUIRE(mshrs.find_chain_tail(50) == 0);
    mshrs.commit();

    // Next cycle: the free is committed; the line has no chain tail.
    mshrs.seed_next();
    REQUIRE(mshrs.find_chain_tail(50) == -1);
    REQUIRE(mshrs.has_free());
}
