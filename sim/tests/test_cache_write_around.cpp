// Targeted coverage for the L1's write-around (no-write-allocate) store-miss
// policy, spec §5.3 *Write miss*. A store miss with no same-line MSHR
// allocates nothing and fetches nothing — its masked bytes go straight to the
// write buffer — and the store→load ordering it would otherwise owe to
// residency is closed instead by the read-ordering screen against the write
// buffer (§5.3.2) plus the external port's same-address ordering (§5.6.1).
//
// General cache behavior lives in test_cache.cpp and chain behavior in
// test_cache_mshr_merging.cpp; the cases here pin the write-around path itself
// and the guard rails that keep it safe.
#include "catch.hpp"
#include "gpu_sim/config.h"
#include "gpu_sim/timing/cache.h"
#include "gpu_sim/timing/load_gather_buffer.h"
#include "gpu_sim/timing/memory_interface.h"
#include "gpu_sim/stats.h"

using namespace gpu_sim;

namespace {

constexpr uint32_t CACHE_SIZE = 4096;
constexpr uint32_t LINE_SIZE = 128;
constexpr uint32_t NUM_SETS = CACHE_SIZE / LINE_SIZE;  // 32
constexpr uint32_t NUM_MSHRS = 4;
constexpr uint32_t WB_DEPTH = 4;
constexpr uint32_t NUM_WARPS = 4;
constexpr uint32_t MEM_LATENCY = 10;
constexpr uint32_t FULL_MASK = 0xFFFFFFFFu;

// Same wiring as test_cache.cpp's CacheFixture, with the store-miss policy
// switched to write-around.
struct WriteAroundFixture {
    Stats stats;
    FixedLatencyMemory mem_if{MEM_LATENCY, stats};
    LoadGatherBufferFile gather_file{NUM_WARPS, stats};
    RegFifo<MemoryResponse> mem_responses;
    RegFifo<MemoryResponse> mem_write_acks;
    L1Cache cache{CACHE_SIZE, LINE_SIZE, NUM_MSHRS, WB_DEPTH,
                  mem_if, gather_file, stats};

    WriteAroundFixture() { mem_if.set_response_queues(&mem_responses, &mem_write_acks); }

    void commit_mem_fifos() {
        mem_responses.commit();
        mem_write_acks.commit();
    }

    void tick_mem(uint32_t cycles) {
        cache.commit();
        mem_if.commit();
        commit_mem_fifos();
        for (uint32_t i = 0; i < cycles; ++i) {
            mem_if.evaluate();
            mem_if.commit();
            commit_mem_fifos();
        }
    }

    // Set false to hold write-through records in the buffer, making its depth
    // a cumulative record of what the compose taps have staged.
    bool drain_writes = true;

    // One full cache+memory tick, including the write-buffer drain.
    void pump() {
        cache.evaluate();
        mem_if.evaluate();
        if (drain_writes) cache.drain_write_buffer();
        cache.commit();
        mem_if.commit();
        gather_file.commit();
        commit_mem_fifos();
    }

    void end_cycle() {
        cache.commit();
        gather_file.commit();
        commit_mem_fifos();
    }

    void claim(uint32_t warp_id, uint8_t dest_reg = 1) {
        gather_file.claim(warp_id,
                          gather_file.current_free_entry(warp_id).value_or(0),
                          dest_reg, /*pc=*/0, /*issue_cycle=*/0,
                          /*raw_instruction=*/0);
        gather_file.commit();
        gather_file.evaluate();
    }

    // ── Driving a multi-cycle attempt ──────────────────────────────────────
    // The cache accepts one command at a time and its effects land many cycles
    // downstream: the array command rank grants the lane<->line network
    // L1_CLIENT_GRANT_LATENCY_CYCLES after the accept, and the compose tap
    // stages a store's write-through record a further N+4 cycles on. This
    // fixture runs the degenerate one-beat network, so N is 1.
    static constexpr uint32_t BEATS = 1;
    static constexpr uint32_t STORE_EFFECT_CYCLES =
        L1_CLIENT_GRANT_LATENCY_CYCLES + BEATS + L1_STORE_RECORD_TRAIL_CYCLES;
    static constexpr uint32_t MISS_SETTLE_CYCLES = MEM_LATENCY + 32;

    void settle(uint32_t cycles) {
        for (uint32_t i = 0; i < cycles; ++i) pump();
    }

    // A miss disposition is registered with its verdict and the MSHR file acts
    // on it L1_ACT_LATENCY_CYCLES later, so the allocation reaches committed
    // state one cycle after that. Nothing about the file is observable before.
    void settle_alloc() {
        settle(L1_ACT_LATENCY_CYCLES + 1);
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

    // Present a store and run out its compose tap, so its record is in the
    // buffer when the helper returns.
    bool store_through(uint32_t line_addr, uint32_t warp_id, uint64_t issue_cycle) {
        if (!accept([&] {
                return cache.process_store(line_addr, warp_id, issue_cycle, 0, 0);
            })) {
            return false;
        }
        settle(STORE_EFFECT_CYCLES);
        return true;
    }

    // Install `line_addr` as a resident, unpinned line via a load miss + fill,
    // retiring its writeback so the cache is left idle.
    bool install_line(uint32_t line_addr, uint32_t warp_id = 0) {
        claim(warp_id);
        std::array<uint32_t, WARP_SIZE> results{};
        if (!accept([&] {
                return cache.process_load(line_addr * LINE_SIZE, warp_id, FULL_MASK,
                                          results, /*issue_cycle=*/0, /*pc=*/0,
                                          /*raw_instruction=*/0);
            })) {
            return false;
        }
        for (uint32_t i = 0; i < MISS_SETTLE_CYCLES; ++i) {
            pump();
            if (gather_file.current_has_result()) {
                (void)gather_file.consume_result();
            }
        }
        return cache.is_idle();
    }
};

} // namespace
TEST_CASE("Write-around: store miss allocates no MSHR and fetches nothing",
          "[cache][write_around]") {
    WriteAroundFixture f;
    f.drain_writes = false;

    REQUIRE(f.store_through(/*line_addr=*/1, /*warp_id=*/0, 1));

    // The store is a miss, but it consumes no MSHR and issues no external
    // read: its bytes went straight to the write buffer.
    REQUIRE(f.stats.store_misses == 1);
    REQUIRE(f.stats.cache_misses == 1);
    REQUIRE(f.stats.write_around_store_misses == 1);
    REQUIRE(f.stats.external_memory_reads == 0);
    REQUIRE(f.cache.active_mshr_count() == 0);
    REQUIRE(f.cache.write_buffer_size() == 1);
    // Nothing was installed and nothing was pinned, and the store was
    // accepted outright — neither the MSHR gate nor the pin gate applies.
    REQUIRE(f.cache.pinned_line_count() == 0);
    REQUIRE_FALSE(f.cache.next_stalled());
}

TEST_CASE("Write-around: store miss charges exactly one write-buffer entry per line request",
          "[cache][write_around]") {
    WriteAroundFixture f;
    f.drain_writes = false;

    // Three store line requests to three distinct missing lines produce three
    // entries — one per request, the same charge a store hit pays.
    REQUIRE(f.store_through(1, 0, 1));
    REQUIRE(f.store_through(2, 0, 2));
    REQUIRE(f.store_through(3, 0, 3));

    REQUIRE(f.cache.write_buffer_size() == 3);
    REQUIRE(f.stats.write_around_store_misses == 3);
    REQUIRE(f.stats.external_memory_reads == 0);
}

TEST_CASE("Write-around: a full record path holds a store miss at its grant",
          "[cache][write_around]") {
    WriteAroundFixture f;
    f.drain_writes = false;

    for (uint32_t i = 0; i < WB_DEPTH; ++i) {
        REQUIRE(f.store_through(i + 1, 0, i + 1));
    }
    REQUIRE(f.cache.write_buffer_size() == WB_DEPTH);

    // Spec §5.3.2's record ledger is tested where the SCATTER is requested —
    // at its own grant — so the next store miss is admitted at the face and
    // then waits in place, charging WRITE_BUFFER_FULL for every cycle it
    // waits. It composes nothing meanwhile: the buffer does not grow.
    const uint64_t stalls_before = f.stats.write_buffer_stall_cycles;
    REQUIRE(f.accept([&] { return f.cache.process_store(99, 0, 99, 0, 0); }));
    f.settle(WriteAroundFixture::STORE_EFFECT_CYCLES);
    REQUIRE(f.cache.next_stall_reason() == CacheStallReason::WRITE_BUFFER_FULL);
    REQUIRE(f.stats.write_buffer_stall_cycles > stalls_before);
    REQUIRE(f.cache.write_buffer_size() == WB_DEPTH);
    REQUIRE(f.cache.active_mshr_count() == 0);
}

TEST_CASE("Write-around: a store miss onto an in-flight fill chains as a secondary",
          "[cache][write_around]") {
    WriteAroundFixture f;
    std::array<uint32_t, WARP_SIZE> results{};
    f.drain_writes = false;

    // A load miss puts a fill for line 5 in flight.
    f.claim(/*warp_id=*/0);
    REQUIRE(f.accept([&] {
        return f.cache.process_load(5 * LINE_SIZE, 0, FULL_MASK, results, 0, 0, 0);
    }));

    // A store to that same line must NOT write around it: the fill's data was
    // read from memory before this store, so an install racing a write-around
    // would leave the resident line stale. It chains as a secondary instead.
    REQUIRE(f.accept([&] { return f.cache.process_store(5, /*warp_id=*/1, 1, 0, 0); }));

    f.settle_alloc();
    REQUIRE(f.stats.mshr_merged_stores == 1);
    REQUIRE(f.stats.write_around_store_misses == 0);
    REQUIRE(f.cache.active_mshr_count() == 2);
    f.settle_alloc();
    REQUIRE(f.cache.secondary_mshr_count() == 1);
    // Still exactly the primary's one fetch — a secondary inherits it.
    REQUIRE(f.stats.external_memory_reads == 1);
    // And nothing has been written through yet: the merge happens at drain.
    REQUIRE(f.cache.write_buffer_size() == 0);
}

TEST_CASE("Write-around: read-ordering screen holds a queued read behind a buffered write",
          "[cache][write_around]") {
    // Spec §5.3.2 / §5.6.1: the screen lives in the transport, on the queued
    // READ, not on the command that allocated it. A miss behind a matching
    // buffered write is accepted and allocates its MSHR normally; what waits is
    // the external read.
    WriteAroundFixture f;
    std::array<uint32_t, WARP_SIZE> results{};
    f.drain_writes = false;

    // Write around line 7; its bytes are now queued, not resident.
    REQUIRE(f.store_through(7, 0, 1));
    REQUIRE(f.cache.write_buffer_size() == 1);

    // A load of that line misses and would fetch pre-store memory. The command
    // is accepted; its read is held at the transport.
    f.claim(/*warp_id=*/0);
    REQUIRE(f.accept([&] {
        return f.cache.process_load(7 * LINE_SIZE, 0, FULL_MASK, results, 2, 0, 0);
    }));
    REQUIRE(f.stats.load_misses == 1);
    f.settle_alloc();
    REQUIRE(f.cache.active_mshr_count() == 1);
    f.settle(4);
    REQUIRE(f.stats.read_screen_hold_cycles >= 1);
    REQUIRE(f.stats.external_memory_reads == 0);

    // Drain the write. The read becomes eligible once the entry has left the
    // buffer, so the write is a full cycle ahead of it at the port.
    f.drain_writes = true;
    for (uint32_t i = 0; i < 8 && f.stats.external_memory_reads == 0; ++i) f.pump();
    REQUIRE(f.cache.write_buffer_size() == 0);
    REQUIRE(f.stats.external_memory_writes == 1);
    REQUIRE(f.stats.external_memory_reads == 1);
    const uint64_t holds = f.stats.read_screen_hold_cycles;
    f.settle(4);
    REQUIRE(f.stats.read_screen_hold_cycles == holds);  // no further holds
}

TEST_CASE("Write-around: the screen holds a read until every matching write has drained",
          "[cache][write_around]") {
    // Spec §5.3.2: the screen is a per-entry line-address equality against the
    // WHOLE buffer, not a head-of-queue check. Two writes to one line are two
    // entries -- there is no write coalescing -- so a read of that line must
    // wait out both. A screen that only compared the head would let the read
    // through after the first drain, ahead of the second write.
    WriteAroundFixture f;
    std::array<uint32_t, WARP_SIZE> results{};
    f.drain_writes = false;

    REQUIRE(f.store_through(7, 0, 1));
    REQUIRE(f.store_through(7, 0, 2));
    REQUIRE(f.cache.write_buffer_size() == 2);
    REQUIRE(f.stats.write_around_store_misses == 2);

    f.claim(/*warp_id=*/0);
    REQUIRE(f.accept([&] {
        return f.cache.process_load(7 * LINE_SIZE, 0, FULL_MASK, results, 3, 0, 0);
    }));
    f.settle(4);
    REQUIRE(f.stats.read_screen_hold_cycles >= 1);
    REQUIRE(f.stats.external_memory_reads == 0);

    // Drain the first. The second still matches, so the read is still held --
    // this is the assertion a head-only screen fails.
    f.cache.drain_write_buffer();
    f.cache.commit();
    f.mem_if.commit();
    f.commit_mem_fifos();
    REQUIRE(f.cache.write_buffer_size() == 1);
    f.settle(4);
    REQUIRE(f.stats.external_memory_reads == 0);
    f.settle_alloc();
    REQUIRE(f.cache.active_mshr_count() == 1);

    // Drain the second: the read becomes eligible.
    f.drain_writes = true;
    for (uint32_t i = 0; i < 8 && f.stats.external_memory_reads == 0; ++i) f.pump();
    REQUIRE(f.cache.write_buffer_size() == 0);
    REQUIRE(f.stats.external_memory_reads == 1);
    REQUIRE(f.stats.external_memory_writes == 2);
}

TEST_CASE("Write-around: a non-matching read is never held",
          "[cache][write_around]") {
    // Spec §5.3.2: reads that match nothing in the write buffer keep the
    // unconditional read-before-write priority. The head still spends its one
    // warm-up cycle while the verdict is computed, but it is never held.
    WriteAroundFixture f;
    std::array<uint32_t, WARP_SIZE> results{};
    f.drain_writes = false;

    REQUIRE(f.store_through(7, 0, 1));
    REQUIRE(f.cache.write_buffer_size() == 1);

    f.claim(/*warp_id=*/0);
    REQUIRE(f.accept([&] {
        return f.cache.process_load(8 * LINE_SIZE, 0, FULL_MASK, results, 2, 0, 0);
    }));
    // Warm-up, then submit. Reads take the wrapper face strictly ahead of the
    // queued write, so the write drains only once the read has gone.
    f.drain_writes = true;
    f.settle(4);

    REQUIRE(f.stats.read_screen_hold_cycles == 0);
    REQUIRE(f.stats.external_memory_reads == 1);
    REQUIRE(f.stats.external_memory_writes == 1);
    REQUIRE(f.cache.write_buffer_size() == 0);
}

TEST_CASE("Write-around: a queued write-through does not pin its set",
          "[cache][write_around]") {
    WriteAroundFixture f;
    std::array<uint32_t, WARP_SIZE> results{};
    f.drain_writes = false;

    // Make line 1 resident, then hit-store it so a write-through is queued.
    REQUIRE(f.install_line(/*line_addr=*/1));
    REQUIRE(f.store_through(1, 0, 1));
    REQUIRE(f.cache.write_buffer_size() == 1);
    REQUIRE(f.stats.store_hits == 1);

    // Queuing a write-through pins nothing (spec §5.3.1 *Line pinning*), so
    // this different-tag miss into the same set is accepted and evicts rather
    // than stalling LINE_PINNED.
    const uint32_t conflicting_line = 1 + NUM_SETS;  // same set, different tag
    f.claim(/*warp_id=*/1);
    REQUIRE(f.accept([&] {
        return f.cache.process_load(conflicting_line * LINE_SIZE, 1, FULL_MASK,
                                    results, 5, 0, 0);
    }));
    REQUIRE(f.stats.line_pin_stall_cycles == 0);
}

TEST_CASE("Write-around: chain pins are untouched", "[cache][write_around]") {
    WriteAroundFixture f;
    std::array<uint32_t, WARP_SIZE> results{};

    // A primary load miss with a dependent secondary: the install pins the
    // line and the pin holds until the chain drains. That chain pin is the
    // design's only pin reason (spec §5.3.1) and write-around does not touch
    // it.
    f.claim(/*warp_id=*/0);
    REQUIRE(f.accept([&] {
        return f.cache.process_load(9 * LINE_SIZE, 0, FULL_MASK, results, 0, 0, 0);
    }));
    f.claim(/*warp_id=*/1);
    REQUIRE(f.accept([&] {
        return f.cache.process_load(9 * LINE_SIZE, 1, FULL_MASK, results, 1, 0, 0);
    }));
    f.settle_alloc();
    REQUIRE(f.cache.secondary_mshr_count() == 1);

    for (uint32_t i = 0; i < WriteAroundFixture::MISS_SETTLE_CYCLES &&
                         f.cache.pinned_line_count() == 0;
         ++i) {
        f.pump();
    }
    REQUIRE(f.cache.pinned_line_count() == 1);
}

// Chain-pinned set, driven by the same fixture: the pin gates a load miss that
// would install a conflicting tag, and does not gate a store that installs
// nothing. Both arms run against the identical pinned state, so the pair is
// the arbitration edge rather than two unrelated observations.
namespace {

// Leaves set `line % NUM_SETS` chain-pinned by `line` with two load secondaries
// still to drain, so the pin survives the probe cycle's drain of the first.
// Stops on the cycle the pin becomes visible, which is one cycle after the
// install's grant and well before any drain runs.
void pin_set_via_chain(WriteAroundFixture& f, uint32_t line) {
    std::array<uint32_t, WARP_SIZE> results{};
    for (uint32_t warp = 0; warp < 3; ++warp) {
        f.claim(warp);
        REQUIRE(f.accept([&] {
            return f.cache.process_load(line * LINE_SIZE, warp, FULL_MASK, results,
                                        warp, 0, 0);
        }));
    }
    f.settle_alloc();
    REQUIRE(f.cache.secondary_mshr_count() == 2);

    for (uint32_t i = 0; i < WriteAroundFixture::MISS_SETTLE_CYCLES &&
                         f.cache.pinned_line_count() == 0;
         ++i) {
        f.pump();
    }
    REQUIRE(f.cache.pinned_line_count() == 1);
    REQUIRE(f.cache.secondary_mshr_count() == 2);
}

} // namespace

TEST_CASE("Write-around: a chain-pinned set gates a conflicting load but not a store",
          "[cache][write_around]") {
    constexpr uint32_t kPinnedLine = 9;
    const uint32_t conflicting_line = kPinnedLine + NUM_SETS;  // same set

    SECTION("a conflicting load miss stalls LINE_PINNED") {
        WriteAroundFixture f;
        std::array<uint32_t, WARP_SIZE> results{};
        pin_set_via_chain(f, kPinnedLine);

        f.claim(/*warp_id=*/2);
        REQUIRE_FALSE(f.cache.process_load(conflicting_line * LINE_SIZE, 2, FULL_MASK,
                                           results, 5, 0, 0));
        REQUIRE(f.cache.next_stall_reason() == CacheStallReason::LINE_PINNED);
        REQUIRE(f.stats.line_pin_stall_cycles == 1);
    }

    SECTION("a store to the same conflicting line is written around unstalled") {
        WriteAroundFixture f;
        f.drain_writes = false;
        pin_set_via_chain(f, kPinnedLine);
        const uint64_t pin_stalls_before = f.stats.line_pin_stall_cycles;

        // Spec §5.3.1 *Allocation*: a written-around store reaches neither the
        // MSHR gate nor the pin gate -- it installs no tag and consumes no
        // MSHR, so it is admitted on write-buffer depth and lane<->line
        // availability alone.
        REQUIRE(f.cache.process_store(conflicting_line, 2, 5, 0, 0));
        REQUIRE(f.stats.write_around_store_misses == 1);
        REQUIRE(f.stats.line_pin_stall_cycles == pin_stalls_before);
        REQUIRE(f.cache.next_stall_reason() != CacheStallReason::LINE_PINNED);
        REQUIRE_FALSE(f.cache.next_stalled());
        f.end_cycle();
        // The pinned line is still resident and still pinned: the store
        // installed nothing and evicted nothing.
        REQUIRE(f.cache.pinned_line_count() == 1);
        f.settle(WriteAroundFixture::STORE_EFFECT_CYCLES);
        REQUIRE(f.cache.write_buffer_size() == 1);
    }
}
