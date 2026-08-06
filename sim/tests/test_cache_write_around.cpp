// Targeted coverage for the write-around (no-write-allocate) L1 store-miss
// policy, selected by SimConfig::l1_write_allocate = false. Under write-around
// a store miss with no same-line MSHR allocates nothing and fetches nothing —
// its bytes go straight to the write buffer — and the store->load ordering
// hole is closed by a read-ordering screen against the write buffer instead of
// by write-ack line pinning.
//
// The default policy (write-allocate) is covered by test_cache.cpp; the cases
// here pin the knob's *differences* and the guard rails that keep them safe.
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
constexpr uint32_t MAX_OUTSTANDING_WRITES = 32;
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
    L1Cache cache{CACHE_SIZE, LINE_SIZE, NUM_MSHRS, WB_DEPTH, MAX_OUTSTANDING_WRITES,
                  mem_if, gather_file, stats, WARP_SIZE, /*write_allocate=*/false};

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

    // One full cache+memory tick, including the write-buffer drain.
    void pump() {
        cache.evaluate();
        mem_if.evaluate();
        cache.drain_write_buffer();
        cache.commit();
        mem_if.commit();
        gather_file.commit();
        commit_mem_fifos();
    }

    void claim(uint32_t warp_id, uint8_t dest_reg = 1) {
        gather_file.claim(warp_id, dest_reg, /*pc=*/0, /*issue_cycle=*/0,
                          /*raw_instruction=*/0);
        gather_file.commit();
        gather_file.evaluate();
    }

    // Install `line_addr` as a resident, unpinned line via a load miss + fill.
    void install_line(uint32_t line_addr, uint32_t warp_id = 0) {
        claim(warp_id);
        std::array<uint32_t, WARP_SIZE> results{};
        REQUIRE(cache.process_load(line_addr * LINE_SIZE, warp_id, FULL_MASK, results,
                                   /*issue_cycle=*/0, /*pc=*/0, /*raw_instruction=*/0));
        tick_mem(MEM_LATENCY);
        cache.handle_responses();
        cache.commit();
        gather_file.commit();
        commit_mem_fifos();
    }
};

} // namespace

TEST_CASE("SimConfig: write-allocate is the default store-miss policy", "[cache][write_around]") {
    // The knob ships dormant: the architectural policy (spec §5.3) is the
    // default, and write-around is opt-in.
    SimConfig config;
    REQUIRE(config.l1_write_allocate);
}

TEST_CASE("Write-around: store miss allocates no MSHR and fetches nothing",
          "[cache][write_around]") {
    WriteAroundFixture f;

    REQUIRE(f.cache.process_store(/*line_addr=*/1, /*warp_id=*/0, 1, 0, 0));
    f.cache.commit();

    // The store is a miss, but it consumes no MSHR and issues no external
    // read: its bytes went straight to the write buffer.
    REQUIRE(f.stats.store_misses == 1);
    REQUIRE(f.stats.cache_misses == 1);
    REQUIRE(f.stats.write_around_store_misses == 1);
    REQUIRE(f.stats.external_memory_reads == 0);
    REQUIRE(f.cache.active_mshr_count() == 0);
    REQUIRE(f.cache.write_buffer_size() == 1);
    // No line was installed, so a later access to it still misses.
    REQUIRE(f.cache.pinned_line_count() == 0);
}

TEST_CASE("Write-around: store miss charges exactly one write-buffer entry per line request",
          "[cache][write_around]") {
    WriteAroundFixture f;

    // Three store line requests to three distinct missing lines produce three
    // entries — one per request, the same charge a store hit pays.
    REQUIRE(f.cache.process_store(1, 0, 1, 0, 0));
    f.cache.commit();
    REQUIRE(f.cache.process_store(2, 0, 2, 0, 0));
    f.cache.commit();
    REQUIRE(f.cache.process_store(3, 0, 3, 0, 0));
    f.cache.commit();

    REQUIRE(f.cache.write_buffer_size() == 3);
    REQUIRE(f.stats.write_around_store_misses == 3);
    REQUIRE(f.stats.external_memory_reads == 0);
}

TEST_CASE("Write-around: a full write buffer backpressures a store miss",
          "[cache][write_around]") {
    WriteAroundFixture f;

    for (uint32_t i = 0; i < WB_DEPTH; ++i) {
        REQUIRE(f.cache.process_store(i + 1, 0, i + 1, 0, 0));
        f.cache.commit();
    }
    REQUIRE(f.cache.write_buffer_size() == WB_DEPTH);

    // The next store miss is refused with WRITE_BUFFER_FULL and leaves no
    // partial state — exactly the store-hit backpressure path.
    f.cache.evaluate();
    REQUIRE_FALSE(f.cache.process_store(99, 0, 99, 0, 0));
    REQUIRE(f.cache.next_stalled());
    REQUIRE(f.cache.next_stall_reason() == CacheStallReason::WRITE_BUFFER_FULL);
    REQUIRE(f.stats.write_buffer_stall_cycles >= 1);
    REQUIRE(f.stats.write_around_store_misses == WB_DEPTH);
    REQUIRE(f.cache.active_mshr_count() == 0);
}

TEST_CASE("Write-around: a store miss onto an in-flight fill chains as a secondary",
          "[cache][write_around]") {
    WriteAroundFixture f;
    std::array<uint32_t, WARP_SIZE> results{};

    // A load miss puts a fill for line 5 in flight.
    f.claim(/*warp_id=*/0);
    REQUIRE(f.cache.process_load(5 * LINE_SIZE, 0, FULL_MASK, results, 0, 0, 0));
    f.cache.commit();
    REQUIRE(f.stats.external_memory_reads == 1);

    // A store to that same line must NOT write around it: the fill's data was
    // read from memory before this store, so an install racing a write-around
    // would leave the resident line stale. It chains as a secondary instead.
    REQUIRE(f.cache.process_store(5, /*warp_id=*/1, 1, 0, 0));
    f.cache.commit();

    REQUIRE(f.stats.mshr_merged_stores == 1);
    REQUIRE(f.stats.write_around_store_misses == 0);
    REQUIRE(f.cache.active_mshr_count() == 2);
    REQUIRE(f.cache.secondary_mshr_count() == 1);
    // Still exactly the primary's one fetch — a secondary inherits it.
    REQUIRE(f.stats.external_memory_reads == 1);
    // And nothing has been written through yet: the merge happens at drain.
    REQUIRE(f.cache.write_buffer_size() == 0);
}

TEST_CASE("Write-around: read-ordering screen holds a load miss behind a queued write",
          "[cache][write_around]") {
    WriteAroundFixture f;
    std::array<uint32_t, WARP_SIZE> results{};

    // Write around line 7; its bytes are now queued, not resident.
    REQUIRE(f.cache.process_store(7, 0, 1, 0, 0));
    f.cache.commit();
    REQUIRE(f.cache.write_buffer_size() == 1);

    // A load of that line misses and would fetch pre-store memory. It is held:
    // refused with no MSHR consumed, no external read, and no miss counted.
    f.claim(/*warp_id=*/0);
    f.cache.evaluate();
    REQUIRE_FALSE(f.cache.process_load(7 * LINE_SIZE, 0, FULL_MASK, results, 2, 0, 0));
    REQUIRE(f.stats.read_screen_hold_cycles == 1);
    REQUIRE(f.stats.external_memory_reads == 0);
    REQUIRE(f.stats.load_misses == 0);
    REQUIRE(f.cache.active_mshr_count() == 0);
    f.cache.commit();

    // Drain the write. The read becomes eligible once the entry has left the
    // buffer, so the write is a full cycle ahead of it at the port.
    f.cache.drain_write_buffer();
    f.cache.commit();
    REQUIRE(f.cache.write_buffer_size() == 0);

    f.cache.evaluate();
    REQUIRE(f.cache.process_load(7 * LINE_SIZE, 0, FULL_MASK, results, 3, 0, 0));
    REQUIRE(f.stats.load_misses == 1);
    REQUIRE(f.stats.external_memory_reads == 1);
    REQUIRE(f.stats.read_screen_hold_cycles == 1);  // no further holds
}

TEST_CASE("Write-around: the screen is line-specific", "[cache][write_around]") {
    WriteAroundFixture f;
    std::array<uint32_t, WARP_SIZE> results{};

    REQUIRE(f.cache.process_store(7, 0, 1, 0, 0));
    f.cache.commit();

    // A miss on a different line is not screened — only same-line reads are
    // ordered behind a queued write.
    f.claim(/*warp_id=*/0);
    f.cache.evaluate();
    REQUIRE(f.cache.process_load(8 * LINE_SIZE, 0, FULL_MASK, results, 2, 0, 0));
    REQUIRE(f.stats.read_screen_hold_cycles == 0);
    REQUIRE(f.stats.external_memory_reads == 1);
}

TEST_CASE("Write-around: a queued write-through does not pin its set",
          "[cache][write_around]") {
    WriteAroundFixture f;
    std::array<uint32_t, WARP_SIZE> results{};

    // Make line 1 resident, then hit-store it so a write-through is queued.
    f.install_line(/*line_addr=*/1);
    REQUIRE(f.cache.process_store(1, 0, 1, 0, 0));
    f.cache.commit();
    REQUIRE(f.cache.write_buffer_size() == 1);
    REQUIRE(f.stats.store_hits == 1);

    // Under write-allocate the queued write-through would pin set 1 until its
    // ack, stalling this different-tag miss LINE_PINNED. Under write-around
    // nothing pins the set: the miss is accepted and evicts.
    const uint32_t conflicting_line = 1 + NUM_SETS;  // same set, different tag
    f.claim(/*warp_id=*/1);
    f.cache.evaluate();
    REQUIRE(f.cache.process_load(conflicting_line * LINE_SIZE, 1, FULL_MASK, results, 5, 0, 0));
    REQUIRE(f.stats.line_pin_stall_cycles == 0);
    REQUIRE(f.stats.write_ack_pin_stall_cycles == 0);
    REQUIRE(f.cache.next_stall_reason() == CacheStallReason::NONE);
}

TEST_CASE("Write-around: chain pins are untouched", "[cache][write_around]") {
    WriteAroundFixture f;
    std::array<uint32_t, WARP_SIZE> results{};

    // A primary load miss with a dependent secondary: the fill installs the
    // line and pins it until the chain drains. That pin is the *chain* pin and
    // the policy knob does not touch it.
    f.claim(/*warp_id=*/0);
    REQUIRE(f.cache.process_load(9 * LINE_SIZE, 0, FULL_MASK, results, 0, 0, 0));
    f.cache.commit();
    f.claim(/*warp_id=*/1);
    REQUIRE(f.cache.process_load(9 * LINE_SIZE, 1, FULL_MASK, results, 1, 0, 0));
    f.cache.commit();
    REQUIRE(f.cache.secondary_mshr_count() == 1);

    f.tick_mem(MEM_LATENCY);
    f.cache.handle_responses();
    f.cache.commit();
    REQUIRE(f.cache.pinned_line_count() == 1);
}
