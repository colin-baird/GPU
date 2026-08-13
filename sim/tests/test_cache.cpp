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

// Common fixture: wire a cache, memory interface, and gather-buffer file
// against a shared Stats object. Each test constructs one of these.
struct CacheFixture {
    Stats stats;
    FixedLatencyMemory mem_if{MEM_LATENCY, stats};
    LoadGatherBufferFile gather_file{NUM_WARPS, stats};
    // The response / write-ack FIFOs are TimingModel-owned in production; the
    // fixture owns local ones and wires them via mem_if.set_response_queues().
    // The fixture's tick helpers commit them in lockstep with the mem_if
    // commit, mirroring the addr-gen-fifo unit-test pattern.
    RegFifo<MemoryResponse> mem_responses;
    RegFifo<MemoryResponse> mem_write_acks;
    L1Cache cache{CACHE_SIZE, LINE_SIZE, NUM_MSHRS, WB_DEPTH,
                  mem_if, gather_file, stats};

    CacheFixture() {
        mem_if.set_response_queues(&mem_responses, &mem_write_acks);
    }

    // Advance the external memory interface by N cycles. The request staged
    // via set_next_*_request needs commit() to flip next_ → current_ before
    // the first evaluate() drains it into in_flight_. Insert that commit at
    // the head so callers can keep a process_load/process_store +
    // tick_mem(MEM_LATENCY) pattern.
    //
    // An MSHR allocated by a preceding process_load/process_store lives in
    // next_entries_ until cache.commit(). tick_mem is always the cycle
    // boundary after the issuing access, so commit the cache here too — this
    // latches the MSHR into current_entries_ before the fill FSM's
    // grant_fill_install reads it via current_at(). The commit is
    // idempotent after an explicit cache.commit() at the same boundary.
    void tick_mem(uint32_t cycles) {
        cache.commit();
        mem_if.commit();
        commit_mem_fifos();
        for (uint32_t i = 0; i < cycles; ++i) {
            mem_if.evaluate();
            // Each loop iteration is one tick, so commit() must follow
            // evaluate() to advance PulseReg<PendingMemoryRequest> slots.
            // Otherwise current_.valid stays true across iterations and
            // evaluate re-submits the same request every cycle.
            mem_if.commit();
            commit_mem_fifos();
        }
    }

    // Tick the gather buffer's per-cycle commit (clears the shared
    // next_port_claimed_ flag at end-of-cycle).
    void end_cycle() {
        cache.commit();
        gather_file.commit();
        commit_mem_fifos();
    }

    // One full cache+memory tick: cache.evaluate() (incl. handle_responses,
    // which consumes one write completion), memory advances, one write-buffer
    // entry drains to memory, then all stages commit. Used to drain
    // write-throughs and retire them from the backend.
    // Set false to hold write-through records in the buffer, making its depth
    // a cumulative record of what the compose taps have staged.
    bool drain_writes = true;

    void pump() {
        // Production sweep order: the gather file evaluates ahead of the cache
        // so a same-cycle FILL/HIT write observes a freshly-applied claim, and
        // so its round-robin pick and x0 drop run every cycle.
        gather_file.evaluate();
        cache.evaluate();
        mem_if.evaluate();
        if (drain_writes) cache.drain_write_buffer();
        cache.commit();
        mem_if.commit();
        gather_file.commit();
        commit_mem_fifos();
    }

    // Commit the cross-stage memory FIFOs in lockstep with mem_if's commit.
    // Mirrors the dedicated ungated cross-stage commit pass in
    // TimingModel::tick().
    void commit_mem_fifos() {
        mem_responses.commit();
        mem_write_acks.commit();
    }

    // The cross-stage RegFifos are owned by the fixture, not mem_if.
    // mem_if.reset() clears in_flight_ and the PulseReg slots; the fixture
    // clears the RegFifos.
    void reset_mem_if() {
        mem_if.reset();
        mem_responses.reset();
        mem_write_acks.reset();
    }

    // Claim the gather buffer for a load on behalf of `warp_id`. The
    // coalescing unit normally does this before the first cache access.
    // The claim is REGISTERED. To keep test ergonomics close to a one-shot
    // call (claim takes effect by the time this helper returns), drive the
    // commit + evaluate phases that move the staged request from next_ →
    // current_ and apply the buffer mutation in-place.
    void claim(uint32_t warp_id, uint8_t dest_reg = 1) {
        gather_file.claim(warp_id,
                          gather_file.current_free_entry(warp_id).value_or(0),
                          dest_reg, /*pc=*/0, /*issue_cycle=*/0,
                          /*raw_instruction=*/0);
        gather_file.commit();
        gather_file.evaluate();
        // The claim's busy level is REGISTERED (§5.2.1): evaluate() writes the
        // staged buffer and the flip publishes it, so the second commit is
        // what makes current_busy() true on return.
        gather_file.commit();
    }

    // ── Driving a multi-cycle attempt ──────────────────────────────────────
    // A command's decision is registered at the accept, the array command rank
    // grants the lane<->line network L1_CLIENT_GRANT_LATENCY_CYCLES later, and
    // the effect lands a further N+3 cycles (a gather) or N+4 (a write-through
    // record) after that. One command is in flight at a time, so a direct-API
    // caller re-presents until the client face frees. `beats` is 1 here — the
    // fixture runs the degenerate one-beat network.

    // Beats one lane<->line operation charges at this fixture's network width.
    static constexpr uint32_t BEATS = 1;
    // Accept -> a gather's lanes / a store's write-through record.
    static constexpr uint32_t HIT_EFFECT_CYCLES =
        L1_CLIENT_GRANT_LATENCY_CYCLES + BEATS + L1_ARRAY_RESULT_TRAIL_CYCLES;
    // Accept -> the writeback request standing at the arbiter. The lanes land
    // at HIT_EFFECT_CYCLES, the completion registers on that edge, and the
    // round-robin pick plus the value store's read follow (§5.2.1).
    static constexpr uint32_t HIT_REQUEST_CYCLES =
        HIT_EFFECT_CYCLES + 1 + LSU_GATHER_WB_REQUEST_CYCLES;
    static constexpr uint32_t STORE_EFFECT_CYCLES =
        L1_CLIENT_GRANT_LATENCY_CYCLES + BEATS + L1_STORE_RECORD_TRAIL_CYCLES;
    // Grant -> the install's completion, which is also the cycle the tag
    // installs and a racing command bounces.
    static constexpr uint32_t INSTALL_TRAIL_CYCLES =
        BEATS + L1_ARRAY_RESULT_TRAIL_CYCLES;
    // Generous budget for a cold miss end to end: the screen's warm-up, the
    // registered submit, the backend latency, the install's arbitration and
    // array pipeline, the primary's replay and its own.
    static constexpr uint32_t MISS_SETTLE_CYCLES = MEM_LATENCY + 32;
    // Accept-to-accept cadence of a command that only allocates.
    static constexpr uint32_t ALLOC_CADENCE = L1_CLIENT_ALLOC_CADENCE_CYCLES;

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
    // attempts, and latch the accepted disposition. Returns false if the face
    // never freed inside the budget.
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

    // Bring `line` into the cache with a load miss, retire its writeback, and
    // leave the cache idle.
    bool install_line(uint32_t line, uint32_t warp_id = 0, uint8_t dest_reg = 1) {
        std::array<uint32_t, WARP_SIZE> values{};
        claim(warp_id, dest_reg);
        if (!accept([&] {
                return cache.process_load(line * LINE_SIZE, warp_id, FULL_MASK,
                                          values, 0, 0, 0);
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

    // Pump until an install has been granted and then up to the cycle before
    // it completes, so the NEXT cache.evaluate() is the install's tag write —
    // the cycle a command presented then races and bounces.
    bool pump_to_install_race(uint32_t budget = 64) {
        for (uint32_t i = 0; i < budget; ++i) {
            pump();
            if (cache.current_last_fill_event().valid &&
                !cache.current_last_fill_event().deferred) {
                for (uint32_t k = 0; k + 1 < INSTALL_TRAIL_CYCLES; ++k) pump();
                return true;
            }
        }
        return false;
    }

    // Stage a command into the REGISTERED slot and run exactly one cycle, so
    // the cache processes it on that cycle's evaluate. The commit flips the
    // staged slot into the committed one; pump()'s own commit clears it again
    // (the memoryless-consumer contract).
    void pump_with_load(uint32_t addr, uint32_t warp_id,
                        const std::array<uint32_t, WARP_SIZE>& values,
                        uint64_t issue_cycle) {
        cache.set_next_load_cmd(addr, warp_id, FULL_MASK, values, issue_cycle, 0, 0);
        cache.commit();
        pump();
    }
    void pump_with_store(uint32_t line_addr, uint32_t warp_id, uint64_t issue_cycle) {
        cache.set_next_store_cmd(line_addr, warp_id, issue_cycle, 0, 0);
        cache.commit();
        pump();
    }
};

std::array<uint32_t, WARP_SIZE> make_results(uint32_t base = 0) {
    std::array<uint32_t, WARP_SIZE> r{};
    for (uint32_t i = 0; i < WARP_SIZE; ++i) {
        r[i] = base + i;
    }
    return r;
}

} // namespace
TEST_CASE("Cache: coalesced load hit populates all 32 gather slots", "[cache]") {
    CacheFixture f;
    auto results = make_results(1000);

    // Install a line via a coalesced load miss + fill.
    f.claim(/*warp_id=*/0);
    REQUIRE(f.accept([&] {
        return f.cache.process_load(256, 0, FULL_MASK, results, 1, 0, 0);
    }));
    REQUIRE(f.stats.load_misses == 1);
    REQUIRE_FALSE(f.gather_file.current_has_result()); // still waiting on fill

    for (uint32_t i = 0; i < CacheFixture::MISS_SETTLE_CYCLES &&
                         !f.gather_file.current_has_result();
         ++i) {
        f.pump();
    }
    // The primary's own replay out of the installed row is what populates the
    // buffer — the install extracts nothing.
    REQUIRE(f.gather_file.current_has_result());
    WritebackEntry wb = f.gather_file.consume_result();
    REQUIRE(wb.valid);
    REQUIRE(wb.warp_id == 0);
    REQUIRE(wb.values[0] == 1000);
    REQUIRE(wb.values[31] == 1031);
    f.end_cycle();
    f.settle(4);

    // Second coalesced load to the same line: HIT. Its lanes reach the gather
    // buffer HIT_EFFECT_CYCLES after the accept — the rank's grant plus the
    // array's own N+3 — all 32 at once, atomically.
    f.claim(/*warp_id=*/0, /*dest_reg=*/7);
    auto results2 = make_results(5000);
    REQUIRE(f.accept([&] {
        return f.cache.process_load(256, 0, FULL_MASK, results2, 2, 0, 0);
    }));
    REQUIRE(f.stats.load_hits == 1);
    REQUIRE_FALSE(f.gather_file.current_has_result());
    f.settle(CacheFixture::HIT_REQUEST_CYCLES);
    REQUIRE(f.gather_file.current_has_result());
    REQUIRE(f.gather_file.buffer(0).filled_count == WARP_SIZE);
    WritebackEntry wb2 = f.gather_file.consume_result();
    REQUIRE(wb2.dest_reg == 7);
    REQUIRE(wb2.values[0] == 5000);
    REQUIRE(wb2.values[31] == 5031);
}

TEST_CASE("Cache: load miss allocates single MSHR and fill lands in gather buffer",
          "[cache]") {
    CacheFixture f;
    auto results = make_results(42);

    f.claim(/*warp_id=*/0, /*dest_reg=*/5);
    REQUIRE(f.accept([&] {
        return f.cache.process_load(256, 0, FULL_MASK, results, 1, 0, 0);
    }));
    REQUIRE(f.stats.load_misses == 1);
    REQUIRE_FALSE(f.gather_file.current_has_result());
    f.settle_alloc();
    REQUIRE(f.cache.active_mshr_count() == 1);

    // The read is published by the MSHR one cycle behind the allocate and then
    // spends the transport screen's warm-up cycle before it is submitted.
    f.settle(L1_ACT_LATENCY_CYCLES + 1);
    REQUIRE(f.stats.external_memory_reads == 1);

    for (uint32_t i = 0; i < CacheFixture::MISS_SETTLE_CYCLES &&
                         !f.gather_file.current_has_result();
         ++i) {
        f.pump();
    }

    // The primary's entry lives until its OWN drain, not until the install:
    // its metadata is what the replay replays with. By the time the lanes are
    // written the release has been presented and the entry is free.
    REQUIRE(f.cache.active_mshr_count() == 0);
    REQUIRE(f.gather_file.current_has_result());
    WritebackEntry wb = f.gather_file.consume_result();
    REQUIRE(wb.dest_reg == 5);
    REQUIRE(wb.values[0] == 42);
}

TEST_CASE("Cache: store hit pushes line into write buffer", "[cache]") {
    CacheFixture f;
    f.drain_writes = false;

    REQUIRE(f.install_line(0));

    // Store to the same line hits. Stores never touch the gather buffer, and
    // the write-through record is the compose tap's own product, staged
    // STORE_EFFECT_CYCLES after the accept.
    REQUIRE(f.accept([&] { return f.cache.process_store(0, 0, 2, 0, 0); }));
    REQUIRE(f.stats.store_hits == 1);
    REQUIRE(f.cache.write_buffer_size() == 0);
    f.settle(CacheFixture::STORE_EFFECT_CYCLES);
    REQUIRE(f.cache.write_buffer_size() == 1);
    REQUIRE_FALSE(f.gather_file.current_busy(0));
}

TEST_CASE("Cache: a store miss installs no tag, so a later load still misses",
          "[cache]") {
    CacheFixture f;
    auto results = make_results();
    f.drain_writes = false;

    // Spec sec 5.3 *Write miss*: the store allocates nothing and fetches
    // nothing; its bytes go to the write buffer and L1 keeps no copy of the
    // line.
    REQUIRE(f.accept([&] { return f.cache.process_store(1, 0, 1, 0, 0); }));
    REQUIRE(f.stats.store_misses == 1);
    REQUIRE(f.stats.write_around_store_misses == 1);
    REQUIRE(f.stats.external_memory_reads == 0);
    REQUIRE(f.cache.active_mshr_count() == 0);
    f.settle(CacheFixture::STORE_EFFECT_CYCLES);
    REQUIRE(f.cache.write_buffer_size() == 1);
    REQUIRE_FALSE(f.gather_file.current_has_result());

    // Drain the write so the read-ordering screen (sec 5.3.2) is not what
    // decides the outcome, then load the same line: it misses and fetches,
    // because nothing was ever installed.
    f.drain_writes = true;
    for (uint32_t i = 0; i < 8 && f.cache.write_buffer_size() > 0; ++i) f.pump();
    REQUIRE(f.cache.write_buffer_size() == 0);

    f.claim(0);
    REQUIRE(f.accept([&] {
        return f.cache.process_load(1 * LINE_SIZE, 0, FULL_MASK, results, 2, 0, 0);
    }));
    REQUIRE(f.stats.load_misses == 1);
    REQUIRE(f.stats.load_hits == 0);
    f.settle_alloc();
    REQUIRE(f.cache.active_mshr_count() == 1);
    f.settle(L1_ACT_LATENCY_CYCLES + 1);
    REQUIRE(f.stats.external_memory_reads == 1);
}

TEST_CASE("Cache: MSHR exhaustion returns false and signals stall", "[cache]") {
    CacheFixture f;
    auto results = make_results();

    // Fill all MSHRs with load misses on distinct lines. A primary's entry now
    // lives until its own drain, so none of these is freed by the fills that
    // land while the loop runs.
    for (uint32_t i = 0; i < NUM_MSHRS; ++i) {
        uint32_t addr = i * LINE_SIZE * 100;
        f.claim(i % NUM_WARPS, static_cast<uint8_t>(i + 1));
        REQUIRE(f.accept([&] {
            return f.cache.process_load(addr, i % NUM_WARPS, FULL_MASK, results,
                                        1, 0, 0);
        }));
    }
    f.settle_alloc();
    REQUIRE(f.cache.active_mshr_count() == NUM_MSHRS);

    // Wait out the last allocate's client-face cadence so the refusal below is
    // the MSHR file's and not the one-command-in-flight rule's.
    f.settle(CacheFixture::ALLOC_CADENCE - 1);

    uint32_t addr = NUM_MSHRS * LINE_SIZE * 100;
    const uint64_t stalls_before = f.stats.mshr_stall_cycles;
    REQUIRE_FALSE(f.cache.process_load(addr, 0, FULL_MASK, results, 2, 0, 0));
    REQUIRE(f.stats.mshr_stall_cycles == stalls_before + 1);
    REQUIRE(f.cache.next_stalled());
    REQUIRE(f.cache.next_stall_reason() == CacheStallReason::MSHR_FULL);
}

TEST_CASE("Cache: MSHR stall clears once a fill completes", "[cache]") {
    CacheFixture f;
    auto results = make_results();

    // Every primary's read is queued in the cache and submitted one per screen
    // turn, so all four of these fetches reach memory and all four fills land.
    for (uint32_t i = 0; i < NUM_MSHRS; ++i) {
        uint32_t addr = i * LINE_SIZE * 100;
        f.claim(i % NUM_WARPS, static_cast<uint8_t>(i + 1));
        REQUIRE(f.accept([&] {
            return f.cache.process_load(addr, i % NUM_WARPS, FULL_MASK, results,
                                        1, 0, 0);
        }));
    }
    f.settle(CacheFixture::ALLOC_CADENCE - 1);

    // Retry load sees the stall.
    REQUIRE_FALSE(f.cache.process_load(NUM_MSHRS * LINE_SIZE * 100, 0, FULL_MASK,
                                       results, 2, 0, 0));
    REQUIRE(f.cache.next_stalled());

    // Drive until the first primary's drain has released its entry, retiring
    // each writeback as it completes so the gather buffers free up.
    for (uint32_t i = 0; i < CacheFixture::MISS_SETTLE_CYCLES * 2 &&
                         f.cache.active_mshr_count() == NUM_MSHRS;
         ++i) {
        f.pump();
        if (f.gather_file.current_has_result()) {
            (void)f.gather_file.consume_result();
        }
    }
    REQUIRE(f.cache.active_mshr_count() < NUM_MSHRS);
    // The entry is released at its drain's GRANT, ahead of the lanes the drain
    // is still delivering; run on until that writeback has been retired.
    for (uint32_t i = 0; i < CacheFixture::HIT_REQUEST_CYCLES + 4; ++i) {
        f.pump();
        if (f.gather_file.current_has_result()) {
            (void)f.gather_file.consume_result();
        }
    }

    // Now that an MSHR is free, the retry is accepted on a warp whose gather
    // buffer has been drained.
    uint32_t free_warp = NUM_WARPS;
    for (uint32_t w = 0; w < NUM_WARPS; ++w) {
        if (!f.gather_file.current_busy(w)) { free_warp = w; break; }
    }
    REQUIRE(free_warp < NUM_WARPS);
    f.claim(free_warp);
    REQUIRE(f.accept([&] {
        return f.cache.process_load(NUM_MSHRS * LINE_SIZE * 100, free_warp,
                                    FULL_MASK, results, 3, 0, 0);
    }));
}

TEST_CASE("Cache: direct-mapped conflict eviction", "[cache]") {
    CacheFixture f;
    auto results = make_results();

    const uint32_t num_sets = CACHE_SIZE / LINE_SIZE;
    const uint32_t line_a = 0;
    const uint32_t line_b = num_sets;  // same set, different tag

    REQUIRE(f.install_line(line_a, /*warp_id=*/0));

    // line_a hits.
    f.claim(0);
    REQUIRE(f.accept([&] {
        return f.cache.process_load(line_a * LINE_SIZE, 0, FULL_MASK, results, 2, 0, 0);
    }));
    REQUIRE(f.stats.load_hits == 1);
    f.settle(CacheFixture::HIT_REQUEST_CYCLES);
    REQUIRE(f.gather_file.current_has_result());
    (void)f.gather_file.consume_result();
    f.end_cycle();
    f.settle(4);

    // line_b maps to the same set but a different tag — its fill evicts A.
    REQUIRE(f.install_line(line_b, /*warp_id=*/0));

    // line_a should now miss (evicted).
    f.claim(0);
    REQUIRE(f.accept([&] {
        return f.cache.process_load(line_a * LINE_SIZE, 0, FULL_MASK, results, 4, 0, 0);
    }));
    REQUIRE(f.stats.load_misses == 3);
    REQUIRE(f.stats.load_hits == 1);
}

// Spec sec 5.3.2's record ledger: the write path's admission is tested where
// the SCATTER is requested -- at its own grant -- and not at the client face.
// A store whose record has nowhere to go is therefore ACCEPTED and waits in
// place, exactly as one that loses the lane<->line network does, charging
// write_buffer_stall_cycles for every cycle it waits.
// (rtl/core/lsu_l1.sv, THE WRITE-THROUGH PATH: "`WRITE_BUFFER_FULL` is still
// the transport's combinational `wr_req_stall`, read the cycle the record
// would be staged".)
TEST_CASE("Cache: a store whose record path is full waits in place at its grant",
          "[cache]") {
    CacheFixture f;
    f.drain_writes = false;

    REQUIRE(f.install_line(0));

    // Saturate the transport's write queue with hits to line 0.
    for (uint32_t i = 0; i < WB_DEPTH; ++i) {
        REQUIRE(f.accept([&] { return f.cache.process_store(0, 0, 1, 0, 0); }));
        f.settle(CacheFixture::STORE_EFFECT_CYCLES);
    }
    REQUIRE(f.cache.write_buffer_size() == WB_DEPTH);

    // The next store is admitted at the face and then waits: its scatter is
    // never granted, so no record is ever composed and the buffer does not
    // grow past its depth.
    const uint64_t stalls_before = f.stats.write_buffer_stall_cycles;
    REQUIRE(f.accept([&] { return f.cache.process_store(0, 0, 1, 0, 0); }));
    f.settle(CacheFixture::STORE_EFFECT_CYCLES);
    REQUIRE(f.stats.write_buffer_stall_cycles > stalls_before);
    REQUIRE(f.cache.next_stall_reason() == CacheStallReason::WRITE_BUFFER_FULL);
    REQUIRE(f.cache.write_buffer_size() == WB_DEPTH);
}

TEST_CASE("Cache: a written-around store held on a full record path drains after a pop",
          "[cache]") {
    CacheFixture f;
    f.drain_writes = false;

    // Spec sec 5.3 *Write miss*: the write path's backpressure applies to a
    // written-around store exactly as to a store hit. Saturate the transport's
    // queue with write-around stores on distinct lines -- no MSHR is consumed,
    // so MSHR_FULL cannot be what holds anything.
    for (uint32_t i = 0; i < WB_DEPTH; ++i) {
        REQUIRE(f.accept([&] { return f.cache.process_store(i + 1, 0, i + 1, 0, 0); }));
        f.settle(CacheFixture::STORE_EFFECT_CYCLES);
    }
    REQUIRE(f.cache.write_buffer_size() == WB_DEPTH);
    REQUIRE(f.cache.active_mshr_count() == 0);

    const uint64_t stalls_before = f.stats.write_buffer_stall_cycles;
    REQUIRE(f.accept([&] { return f.cache.process_store(99, 0, 99, 0, 0); }));
    f.settle(CacheFixture::STORE_EFFECT_CYCLES);
    REQUIRE(f.cache.next_stall_reason() == CacheStallReason::WRITE_BUFFER_FULL);
    REQUIRE(f.stats.write_buffer_stall_cycles > stalls_before);
    // The held store composed nothing: the buffer did not grow and the
    // write-around counter counts only the stores that were dispositioned.
    f.cache.commit();
    REQUIRE(f.cache.write_buffer_size() == WB_DEPTH);
    REQUIRE(f.stats.write_around_store_misses == WB_DEPTH + 1);

    // drain_write_buffer() only STAGES the pop; commit() applies it, and only
    // then does the held scatter see room. It then composes its record and
    // refills the queue with no further command at the face.
    f.cache.drain_write_buffer();
    f.cache.commit();
    REQUIRE(f.cache.write_buffer_size() == WB_DEPTH - 1);

    f.settle(CacheFixture::STORE_EFFECT_CYCLES);
    REQUIRE(f.cache.write_buffer_size() == WB_DEPTH);
    REQUIRE(f.stats.write_around_store_misses == WB_DEPTH + 1);
    REQUIRE(f.cache.active_mshr_count() == 0);
}

TEST_CASE("Cache: reset clears all state", "[cache]") {
    CacheFixture f;
    auto results = make_results();

    REQUIRE(f.install_line(0));

    // Verify it hits.
    f.claim(0);
    auto before = f.stats.load_hits;
    REQUIRE(f.accept([&] {
        return f.cache.process_load(0, 0, FULL_MASK, results, 2, 0, 0);
    }));
    REQUIRE(f.stats.load_hits == before + 1);
    f.settle(CacheFixture::HIT_REQUEST_CYCLES);
    REQUIRE(f.gather_file.current_has_result());
    (void)f.gather_file.consume_result();
    f.end_cycle();

    f.cache.reset();
    f.reset_mem_if();
    f.gather_file.reset();

    // After reset, the same address should miss again.
    f.claim(0);
    auto hits = f.stats.load_hits;
    auto misses = f.stats.load_misses;
    REQUIRE(f.accept([&] {
        return f.cache.process_load(0, 0, FULL_MASK, results, 3, 0, 0);
    }));
    REQUIRE(f.stats.load_hits == hits);
    REQUIRE(f.stats.load_misses == misses + 1);
}

// ----------------------------------------------------------------------------
// Fill-conflict command retry.
//
// The tag array is a REGISTERED current_/next_ pair, and an install's tag write
// lands on the cycle the install COMPLETES (grant + N + 3), not on the cycle
// the fill was taken. A load or store command presented on that cycle is
// rejected (next_cmd_ready() false, fill_conflict_retry_cycles bumped) and
// re-staged by coalescing; on the retry it reads the committed post-fill tags.
// ----------------------------------------------------------------------------

TEST_CASE("Cache: store racing a same-set fill is retried then hits", "[cache]") {
    CacheFixture f;
    auto results = make_results();
    f.drain_writes = false;

    // Bring line 0 (set 0) toward residency via a load miss on warp 0.
    f.claim(0);
    REQUIRE(f.accept([&] {
        return f.cache.process_load(0, 0, FULL_MASK, results, 1, 0, 0);
    }));

    // Present a store to set 0 on the cycle the install completes.
    REQUIRE(f.pump_to_install_race());
    f.pump_with_store(/*line_addr=*/0, 0, 2);
    REQUIRE_FALSE(f.cache.next_cmd_ready());
    REQUIRE(f.stats.fill_conflict_retry_cycles == 1);
    // The rejected store left no partial state: nothing entered the WB.
    REQUIRE(f.cache.write_buffer_size() == 0);

    // The install itself completed regardless of the racing command, and the
    // primary's replay delivers its lanes.
    for (uint32_t i = 0; i < 32 && !f.gather_file.current_has_result(); ++i) f.pump();
    REQUIRE(f.gather_file.current_has_result());
    (void)f.gather_file.consume_result();
    f.end_cycle();

    // Retry: no install this cycle -> it reads the committed post-fill tags
    // and hits.
    REQUIRE(f.accept([&] { return f.cache.process_store(0, 0, 3, 0, 0); }));
    REQUIRE(f.stats.store_hits == 1);
    f.settle(CacheFixture::STORE_EFFECT_CYCLES);
    REQUIRE(f.cache.write_buffer_size() == 1);
    REQUIRE(f.stats.fill_conflict_retry_cycles == 1);  // no spurious retry
}

TEST_CASE("Cache: load racing a same-set fill is retried then hits", "[cache]") {
    CacheFixture f;
    auto results = make_results(2000);

    // Load miss to line 0 (set 0) on warp 0.
    f.claim(0);
    REQUIRE(f.accept([&] {
        return f.cache.process_load(0, 0, FULL_MASK, results, 1, 0, 0);
    }));

    // A fresh load to the SAME line on warp 1, presented on the install cycle.
    REQUIRE(f.pump_to_install_race());
    f.claim(1, /*dest_reg=*/3);
    auto results2 = make_results(9000);
    f.pump_with_load(0, 1, results2, 2);
    // The load racing the install is retried exactly as a store would be.
    REQUIRE_FALSE(f.cache.next_cmd_ready());
    REQUIRE(f.stats.fill_conflict_retry_cycles == 1);
    REQUIRE(f.stats.load_hits == 0);
    REQUIRE(f.stats.load_misses == 1);   // no second miss allocated

    // The primary's replay delivers warp 0's data.
    for (uint32_t i = 0; i < 32 && !f.gather_file.current_has_result(); ++i) f.pump();
    REQUIRE(f.gather_file.current_has_result());
    (void)f.gather_file.consume_result();
    f.end_cycle();

    // Retry: the load now reads the committed post-fill tags and hits.
    REQUIRE(f.accept([&] {
        return f.cache.process_load(0, 1, FULL_MASK, results2, 3, 0, 0);
    }));
    REQUIRE(f.stats.load_hits == 1);
    REQUIRE(f.stats.load_misses == 1);
}

TEST_CASE("Cache: load racing an evicting fill misses cleanly on retry", "[cache]") {
    CacheFixture f;
    auto results = make_results();
    const uint32_t num_sets = CACHE_SIZE / LINE_SIZE;
    const uint32_t line_a = 0;                 // set 0, tag 0
    const uint32_t line_b = num_sets;          // set 0, tag 1 (conflicts with A)

    REQUIRE(f.install_line(line_a, /*warp_id=*/0));

    // Load miss to line B (same set, different tag) — its fill will evict A.
    f.claim(1);
    REQUIRE(f.accept([&] {
        return f.cache.process_load(line_b * LINE_SIZE, 1, FULL_MASK, results, 2, 0, 0);
    }));

    // A load to line A presented on B's install cycle.
    REQUIRE(f.pump_to_install_race());
    f.claim(2, /*dest_reg=*/4);
    f.pump_with_load(line_a * LINE_SIZE, 2, results, 3);
    REQUIRE_FALSE(f.cache.next_cmd_ready());
    REQUIRE(f.stats.fill_conflict_retry_cycles == 1);
    auto misses_before = f.stats.load_misses;

    for (uint32_t i = 0; i < 32 && !f.gather_file.current_has_result(); ++i) f.pump();
    (void)f.gather_file.consume_result();   // B's fill data
    f.end_cycle();

    // Retry: set 0 now holds B; the load to A misses cleanly (no stale hit).
    REQUIRE(f.accept([&] {
        return f.cache.process_load(line_a * LINE_SIZE, 2, FULL_MASK, results, 4, 0, 0);
    }));
    REQUIRE(f.stats.load_misses == misses_before + 1);
    REQUIRE(f.stats.load_hits == 0);   // never a stale hit on the evicted line
}

TEST_CASE("Cache: orphaned-secondary regression — load racing a lone-primary fill",
          "[cache]") {
    CacheFixture f;
    auto results = make_results(7000);

    // Lone primary: a single load miss to line 0, no dependent chain.
    f.claim(0);
    REQUIRE(f.accept([&] {
        return f.cache.process_load(0, 0, FULL_MASK, results, 1, 0, 0);
    }));
    // The file allocates L1_ACT_LATENCY_CYCLES after the accept and the MSHR
    // publishes its read one cycle later.
    f.settle(L1_ACT_LATENCY_CYCLES + 1);
    REQUIRE(f.stats.external_memory_reads == 1);

    // A fresh load to the same line presented on the install cycle. The retry
    // must reject it BEFORE it reaches find_chain_tail — otherwise (retry
    // restricted to stores) it would chain a secondary onto a chain whose
    // primary is about to replay, or allocate a duplicate fetch.
    REQUIRE(f.pump_to_install_race());
    f.claim(1, /*dest_reg=*/6);
    auto results2 = make_results(123);
    f.pump_with_load(0, 1, results2, 2);
    REQUIRE_FALSE(f.cache.next_cmd_ready());
    REQUIRE(f.stats.fill_conflict_retry_cycles == 1);
    // No second external fetch, no secondary MSHR allocated.
    REQUIRE(f.stats.external_memory_reads == 1);
    REQUIRE(f.stats.mshr_merged_loads == 0);

    for (uint32_t i = 0; i < 32 && !f.gather_file.current_has_result(); ++i) f.pump();
    (void)f.gather_file.consume_result();
    f.end_cycle();
    f.settle(4);
    // The lone primary was released at its own drain; nothing chained to it.
    REQUIRE(f.cache.active_mshr_count() == 0);

    // Retry: the load hits the now-resident line; no undrained secondary.
    REQUIRE(f.accept([&] {
        return f.cache.process_load(0, 1, FULL_MASK, results2, 3, 0, 0);
    }));
    REQUIRE(f.stats.load_hits == 1);
    REQUIRE(f.stats.external_memory_reads == 1);
    f.settle(CacheFixture::HIT_REQUEST_CYCLES);
    REQUIRE(f.gather_file.current_has_result());
    (void)f.gather_file.consume_result();
    f.end_cycle();
    f.settle(4);
    // Cache fully drained: no leaked MSHR, sim can terminate.
    REQUIRE(f.cache.is_idle());
}

TEST_CASE("Cache: store hit racing an evicting fill retries into a miss", "[cache]") {
    CacheFixture f;
    auto results = make_results();
    f.drain_writes = false;
    const uint32_t num_sets = CACHE_SIZE / LINE_SIZE;
    const uint32_t line_a = 0;            // set 0, tag 0
    const uint32_t line_b = num_sets;     // set 0, tag 1

    REQUIRE(f.install_line(line_a, /*warp_id=*/0));

    // Load-miss to line B — its install evicts A from set 0. B's chain pin
    // clears when B's own primary drains, so the racing store retries into a
    // clean miss rather than stalling LINE_PINNED.
    f.claim(1);
    REQUIRE(f.accept([&] {
        return f.cache.process_load(line_b * LINE_SIZE, 1, FULL_MASK, results, 2, 0, 0);
    }));

    // A store to line A presented on B's install cycle. Without the
    // fill-conflict retry this would incorrectly "hit" the doomed line and
    // queue a write-through for it.
    auto store_hits_before = f.stats.store_hits;
    auto store_misses_before = f.stats.store_misses;
    REQUIRE(f.pump_to_install_race());
    f.pump_with_store(line_a, 0, 3);
    REQUIRE_FALSE(f.cache.next_cmd_ready());
    REQUIRE(f.stats.fill_conflict_retry_cycles == 1);
    REQUIRE(f.stats.store_hits == store_hits_before);   // did not hit doomed A

    for (uint32_t i = 0; i < 32 && !f.gather_file.current_has_result(); ++i) f.pump();
    (void)f.gather_file.consume_result();               // B's load fill data
    f.end_cycle();
    f.settle(4);

    // Retry: set 0 holds B (its pin cleared with the primary's drain); the
    // store to A is correctly a miss and is written around.
    REQUIRE(f.accept([&] { return f.cache.process_store(line_a, 0, 4, 0, 0); }));
    REQUIRE(f.stats.store_misses == store_misses_before + 1);
    REQUIRE(f.stats.store_hits == store_hits_before);
}

TEST_CASE("Cache: a fill is never blocked by a same-set command", "[cache]") {
    CacheFixture f;
    auto results = make_results(4242);

    // Load miss to line 0; the fill is pending.
    f.claim(0);
    REQUIRE(f.accept([&] {
        return f.cache.process_load(0, 0, FULL_MASK, results, 1, 0, 0);
    }));

    // A store command to the same set is presented on the install cycle.
    REQUIRE(f.pump_to_install_race());
    f.pump_with_store(0, 0, 2);
    // The command was rejected, but the install completed unconditionally and
    // the primary's replay follows it.
    REQUIRE_FALSE(f.cache.next_cmd_ready());
    for (uint32_t i = 0; i < 32 && !f.gather_file.current_has_result(); ++i) f.pump();
    REQUIRE(f.gather_file.current_has_result());
    (void)f.gather_file.consume_result();
    f.end_cycle();
    f.settle(4);
    REQUIRE(f.cache.active_mshr_count() == 0);   // the replay released the entry
}

TEST_CASE("Cache: command to a set with no fill is not spuriously retried",
          "[cache]") {
    CacheFixture f;
    f.drain_writes = false;

    REQUIRE(f.install_line(0));

    // A store to set 0 with no install landing this cycle proceeds normally.
    f.pump_with_store(0, 0, 2);
    REQUIRE(f.cache.next_cmd_ready());
    REQUIRE(f.stats.fill_conflict_retry_cycles == 0);
    REQUIRE(f.stats.store_hits == 1);
}


// ----------------------------------------------------------------------------
// The write buffer is a REGISTERED, single-enqueue-port FIFO mutated only at
// commit().
// ----------------------------------------------------------------------------

TEST_CASE("Cache: the write buffer is not fall-through", "[cache]") {
    CacheFixture f;
    f.drain_writes = false;

    REQUIRE(f.install_line(0));

    // A store hit's record is staged by the compose tap STORE_EFFECT_CYCLES
    // after the accept. The registered FIFO is not mutated until commit, so on
    // the staging cycle write_buffer_size() still reads 0 and a same-cycle
    // drain sees the committed (empty) buffer and submits nothing.
    REQUIRE(f.accept([&] { return f.cache.process_store(0, 0, 2, 0, 0); }));
    f.settle(CacheFixture::STORE_EFFECT_CYCLES - 1);
    REQUIRE(f.cache.write_buffer_size() == 0);
    f.cache.evaluate();                              // the staging cycle
    REQUIRE(f.cache.write_buffer_size() == 0);
    f.cache.drain_write_buffer();
    REQUIRE(f.stats.external_memory_writes == 0);   // nothing submitted here
    f.end_cycle();   // commit: the staged enqueue lands now

    // Next cycle: the entry is in the buffer and is submittable — not before.
    REQUIRE(f.cache.write_buffer_size() == 1);
    f.cache.drain_write_buffer();
    REQUIRE(f.stats.external_memory_writes == 1);
}

TEST_CASE("Cache: the write buffer takes at most one record per cycle",
          "[cache]") {
    // Spec sec 5.3.2: the write buffer has a single enqueue port. The
    // lane<->line network grants one operation per cycle and every compose
    // tap's record trails its own grant by the same fixed span, so two records
    // can never be staged on one cycle — a store hit and a store-secondary
    // drain both land, one after the other, and neither is ever refused.
    CacheFixture f;
    auto results = make_results();
    f.drain_writes = false;
    const uint32_t line_a = 0;            // set 0
    const uint32_t line_b = 1;            // set 1 — distinct set, no conflict

    REQUIRE(f.install_line(line_a, /*warp_id=*/0));

    // Open a chain on line B with a load primary, then a same-line store that
    // chains as a secondary rather than writing around (spec sec 5.3).
    f.claim(1);
    REQUIRE(f.accept([&] {
        return f.cache.process_load(line_b * LINE_SIZE, 1, FULL_MASK, results, 2, 0, 0);
    }));
    REQUIRE(f.accept([&] { return f.cache.process_store(line_b, 1, 3, 0, 0); }));
    f.settle_alloc();
    REQUIRE(f.stats.mshr_merged_stores == 1);
    REQUIRE(f.stats.write_around_store_misses == 0);

    // A store hit to line A presented while B's chain is in flight. Both
    // records reach the buffer; the enqueue port is never contended.
    const uint64_t port_conflicts_before = f.stats.write_buffer_port_conflict_cycles;
    REQUIRE(f.accept([&] { return f.cache.process_store(line_a, 0, 4, 0, 0); }, 64));
    REQUIRE(f.stats.store_hits == 1);

    for (uint32_t i = 0; i < CacheFixture::MISS_SETTLE_CYCLES * 2 &&
                         f.cache.secondary_mshr_count() > 0;
         ++i) {
        f.pump();
        if (f.gather_file.current_has_result()) {
            (void)f.gather_file.consume_result();
        }
    }
    f.settle(CacheFixture::STORE_EFFECT_CYCLES);
    REQUIRE(f.cache.secondary_mshr_count() == 0);
    REQUIRE(f.cache.write_buffer_size() == 2);
    REQUIRE(f.stats.write_buffer_port_conflict_cycles == port_conflicts_before);
}

TEST_CASE("Cache: terminates with the registered MSHR file", "[cache]") {
    CacheFixture f;
    auto results = make_results();

    f.claim(0);
    REQUIRE(f.accept([&] {
        return f.cache.process_load(0, 0, FULL_MASK, results, 1, 0, 0);
    }));
    REQUIRE_FALSE(f.cache.is_idle());   // an active MSHR keeps the cache busy

    for (uint32_t i = 0; i < 200 && !f.cache.is_idle(); ++i) {
        f.pump();
        if (f.gather_file.current_has_result()) {
            (void)f.gather_file.consume_result();
        }
    }
    REQUIRE(f.cache.is_idle());   // registered MSHR file drains cleanly
}
