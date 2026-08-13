// Subsystem-direct comparison of the clean-room memory reference (Group C of
// resources/timing_reference_traces.md, primitive P5) against the actual
// timing model — coalescing -> L1 cache -> external memory interface -> load
// gather buffer, driven one cycle at a time, bypassing fetch/decode/issue.
//
// PURPOSE. The full-pipeline run in test_reference_traces.cpp confirmed memory
// *relative/structural* facts and the aggregate load latency, but could not
// isolate the individual P5 cache<->memory edges (the flagged ambiguities:
// fixed-latency counted from submit vs. admit, and response read same cycle vs.
// next). This harness ticks the memory subsystem directly so each milestone
// cycle is observable, pinning those edges exactly.
//
// ===========================================================================
// JUDGMENT CALLS / AMBIGUITIES (these govern how to read every cycle below)
// ===========================================================================
//
// J1. TICK ORDERING. In an isolation harness the measured cycle count is a
//     function of the evaluate/commit order. To measure the *simulator* and
//     not the harness, tick() below mirrors TimingModel::tick()'s non-panic
//     memory sweep EXACTLY (timing_model.cpp:643-797):
//         gather.evaluate -> cache.evaluate -> mem_if.evaluate_fabric ->
//         mem_if.evaluate_dram -> cache.drain_write_buffer -> coalescing.evaluate
//       then commits, then the cross-stage FIFO commit pass
//         (addr_gen_fifo, mem_responses, mem_write_acks).
//     NOTE this differs from the pre-existing test_coalescing.cpp CoalFixture,
//     which runs coalescing BEFORE mem_if. The difference is observationally
//     null (coalescing and mem_if share no same-cycle edge — coalescing reads
//     only cache.next_cmd_ready, asserted by cache.evaluate which precedes both
//     orderings), but the production order is used here to remove the question.
//     The writeback arbiter is omitted: the gather buffer's writeback-ready
//     signal (current_has_result) is the milestone of interest; the
//     gather->arbiter->regfile edge is a separate REGISTERED cycle accounted
//     for by P2/§4.7, not by P5.
//
// J2. SEED. The harness does not call gather/coalescing seed_next() per cycle.
//     The production seed phase exists to make a writeback-STALL re-evaluation
//     idempotent; this harness has no writeback-stall path (no arbiter), so
//     commit (current_=next_) already re-establishes next_==current_ for the
//     next evaluate. This matches the proven CoalFixture, which also omits it.
//
// J3. CYCLE ORIGIN. cycle starts at 0 after settle_ldst() has placed the op in
//     the addr-gen FIFO; the first tick() makes it 1. All reported milestones
//     are these tick indices. Differences between milestones are the robust
//     quantities; the absolute origin is a harness convention, not a contract.
//
// J4. MILESTONE DETECTION. Each milestone is the FIRST tick on which the
//     relevant COMMITTED signal is observed after the cycle's commit:
//       t_cmd     total_line_requests first nonzero (coalescer pulled batch)
//       t_miss    load_misses|store_misses first nonzero (cache consumed cmd)
//       t_extread external_memory_reads first nonzero
//       t_fill    cache.current_last_fill_event().valid first true
//       t_wb      gather_file.current_has_result() first true (loads)
//     These are REGISTERED accessors read after commit, so a milestone's tick
//     index is the cycle whose commit made it visible.

#include "catch.hpp"

#include "gpu_sim/timing/coalescing_unit.h"
#include "gpu_sim/timing/ldst_unit.h"
#include "gpu_sim/timing/cache.h"
#include "gpu_sim/timing/load_gather_buffer.h"
#include "gpu_sim/timing/memory_interface.h"
#include "gpu_sim/stats.h"

#include <array>
#include <cstdint>

using namespace gpu_sim;

namespace {

constexpr uint32_t LINE_SIZE = 128;
constexpr uint32_t CACHE_SIZE = 4096;
constexpr uint32_t WB_DEPTH = 8;
constexpr uint32_t NUM_WARPS = 4;
constexpr uint32_t MEM_LATENCY = 17;  // spec default — the value the reference uses

DispatchInput make_load_dispatch(uint32_t warp_id, uint8_t dest_reg,
                                 const std::array<uint32_t, WARP_SIZE>& addrs) {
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
    input.trace.decoded.rd = dest_reg;
    input.trace.decoded.has_rd = true;
    for (uint32_t i = 0; i < WARP_SIZE; ++i) {
        input.trace.results[i] = 100 + i;
        input.trace.mem_size[i] = 4;
    }
    return input;
}

DispatchInput make_store_dispatch(uint32_t warp_id,
                                  const std::array<uint32_t, WARP_SIZE>& addrs) {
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
    for (uint32_t i = 0; i < WARP_SIZE; ++i) {
        input.trace.mem_size[i] = 4;
        input.trace.store_data[i] = i;
    }
    return input;
}

std::array<uint32_t, WARP_SIZE> one_line(uint32_t base) {
    std::array<uint32_t, WARP_SIZE> a{};
    for (uint32_t i = 0; i < WARP_SIZE; ++i) a[i] = base + i * 4;  // all in one 128B line
    return a;
}

struct MemFix {
    Stats stats;
    FixedLatencyMemory mem_if;
    LoadGatherBufferFile gather_file{NUM_WARPS, stats};
    RegFifo<MemoryResponse> mem_responses{};
    RegFifo<MemoryResponse> mem_write_acks{};
    L1Cache cache;
    LdStUnit ldst{8, 4, stats};
    CoalescingUnit coal;
    RegFifo<AddrGenFIFOEntry> addr_gen_fifo{};
    uint64_t cycle = 0;

    explicit MemFix(uint32_t num_mshrs)
        : mem_if(MEM_LATENCY, stats),
          cache(CACHE_SIZE, LINE_SIZE, num_mshrs, WB_DEPTH,
                mem_if, gather_file, stats),
          coal(ldst, cache, gather_file, LINE_SIZE, stats) {
        ldst.set_addr_gen_fifo(&addr_gen_fifo);
        coal.set_addr_gen_fifo(&addr_gen_fifo);
        mem_if.set_response_queues(&mem_responses, &mem_write_acks);
    }

    // One memory-subsystem cycle in TimingModel::tick() order (judgment call J1).
    void tick() {
        gather_file.evaluate();
        cache.evaluate();
        mem_if.evaluate_fabric();
        mem_if.evaluate_dram();
        cache.drain_write_buffer();
        coal.evaluate();
        coal.commit();
        cache.commit();
        mem_if.commit();
        gather_file.commit();
        addr_gen_fifo.commit();
        mem_responses.commit();
        mem_write_acks.commit();
        ++cycle;
    }

    void inject_load(uint32_t warp, uint8_t dest, const std::array<uint32_t, WARP_SIZE>& addrs) {
        ldst.accept(make_load_dispatch(warp, dest, addrs), cycle);
        for (uint32_t i = 0; i < 16 && ldst.current_fifo_empty(); ++i) {
            ldst.evaluate();
            ldst.commit();
            addr_gen_fifo.commit();
        }
    }
    void inject_store(uint32_t warp, const std::array<uint32_t, WARP_SIZE>& addrs) {
        ldst.accept(make_store_dispatch(warp, addrs), cycle);
        for (uint32_t i = 0; i < 16 && ldst.current_fifo_empty(); ++i) {
            ldst.evaluate();
            ldst.commit();
            addr_gen_fifo.commit();
        }
    }
};

struct Milestones {
    int64_t t_cmd = -1, t_miss = -1, t_extread = -1, t_fill = -1, t_wb = -1;
};

// Tick until the gather buffer raises a writeback (or budget exhausted),
// recording the first cycle each milestone becomes visible.
Milestones drive_load(MemFix& f, uint32_t warp, uint32_t budget) {
    Milestones m;
    for (uint32_t i = 0; i < budget; ++i) {
        f.tick();
        if (m.t_cmd < 0 && f.stats.total_line_requests > 0)
            m.t_cmd = static_cast<int64_t>(f.cycle);
        if (m.t_miss < 0 && f.stats.load_misses > 0)
            m.t_miss = static_cast<int64_t>(f.cycle);
        if (m.t_extread < 0 && f.stats.external_memory_reads > 0)
            m.t_extread = static_cast<int64_t>(f.cycle);
        if (m.t_fill < 0 && f.cache.current_last_fill_event().valid)
            m.t_fill = static_cast<int64_t>(f.cycle);
        if (m.t_wb < 0 && f.gather_file.current_has_result()) {
            m.t_wb = static_cast<int64_t>(f.cycle);
            break;
        }
    }
    return m;
}

}  // namespace

// ============================================================================
// C2 — coalesced load miss -> fill. Pins the two open P5 edges.
// ============================================================================
TEST_CASE("RefMem C2: coalesced miss milestone timing pins the cache<->memory edges",
          "[reftrace][memory][C2]") {
    MemFix f(/*num_mshrs=*/4);
    f.inject_load(0, 5, one_line(256));
    const Milestones m = drive_load(f, 0, 200);

    REQUIRE(m.t_cmd > 0);
    REQUIRE(m.t_miss > 0);
    REQUIRE(m.t_fill > 0);
    REQUIRE(m.t_wb > 0);
    CAPTURE(m.t_cmd, m.t_miss, m.t_extread, m.t_fill, m.t_wb, MEM_LATENCY);

    CHECK(f.stats.total_line_requests == 1);    // one unique line
    CHECK(f.stats.unique_lines_histogram[0] == 1);
    CHECK(f.stats.load_misses == 1);
    CHECK(f.stats.external_memory_reads == 1);

    // The edges, each derived from the controller's own schedule (spec §5.3):
    //
    //   cmd->miss           the coalescer's ELECT and MATCH cycles plus the
    //                       registered coalescing->cache command edge (§5.2):
    //                       t_cmd is the meta pop, where the unique-lines
    //                       accounting lands, and the request stands three
    //                       cycles later.
    //   miss->extread        the miss's disposition is registered with its
    //                        verdict and the MSHR file allocates for it
    //                        L1_ACT_LATENCY_CYCLES later; the MSHR then
    //                        publishes the primary's read, which spends the
    //                        transport screen's one warm-up cycle before it is
    //                        submitted (§5.6.1).
    //   extread->fill        the request is admitted the cycle after it is
    //                        staged, the backend counts MEM_LATENCY, the
    //                        response FIFO presents it one cycle later (B), and
    //                        the fill FSM's descriptor read + pin-defer verdict
    //                        + the array command rank put the INSTALL on the
    //                        network at B+5.
    //   fill->wb             the install completes BEATS+3 cycles after its
    //                        grant; the primary's own GATHER replay is granted
    //                        the cycle after that and writes its lanes another
    //                        BEATS+3 on (the install extracts nothing), and the
    //                        gather file's pick plus its value-store read put
    //                        the writeback request three cycles further out
    //                        (§5.2.1).
    constexpr int64_t kBeats = 1;   // the fixture's degenerate one-beat network
    constexpr int64_t kArrayTrail = kBeats + L1_ARRAY_RESULT_TRAIL_CYCLES;
    CHECK(m.t_miss - m.t_cmd ==
          static_cast<int64_t>(LSU_COAL_ELECTION_CYCLES) + 1);
    CHECK(m.t_extread - m.t_miss ==
          static_cast<int64_t>(L1_ACT_LATENCY_CYCLES) + 1);
    CHECK(m.t_fill - m.t_extread ==
          static_cast<int64_t>(MEM_LATENCY) + 1 +
              static_cast<int64_t>(L1_FILL_ARBITRATION_CYCLES +
                                   L1_RANK_LATENCY_CYCLES));
    CHECK(m.t_wb - m.t_fill ==
          2 * kArrayTrail + 1 +
              static_cast<int64_t>(LSU_GATHER_WB_REQUEST_CYCLES));
}

// ============================================================================
// C1 — coalesced load HIT (line warmed by a prior miss). cmd -> extract -> wb.
// ============================================================================
TEST_CASE("RefMem C1: coalesced hit retires without an external read", "[reftrace][memory][C1]") {
    MemFix f(/*num_mshrs=*/4);

    // Warm line 256 with a first (miss) load and drain its writeback.
    f.inject_load(0, 5, one_line(256));
    (void)drive_load(f, 0, 200);
    REQUIRE(f.gather_file.current_has_result());
    (void)f.gather_file.consume_result();
    for (uint32_t i = 0; i < 4; ++i) f.tick();  // let the gather buffer release

    const uint64_t reads_before = f.stats.external_memory_reads;
    const uint64_t cmd_before = f.stats.total_line_requests;

    // Second load to the same line: HIT.
    f.inject_load(0, 7, one_line(256));
    int64_t t_cmd = -1, t_wb = -1;
    for (uint32_t i = 0; i < 60; ++i) {
        f.tick();
        if (t_cmd < 0 && f.stats.total_line_requests > cmd_before) t_cmd = static_cast<int64_t>(f.cycle);
        if (f.gather_file.current_has_result()) { t_wb = static_cast<int64_t>(f.cycle); break; }
    }
    REQUIRE(t_cmd > 0);
    REQUIRE(t_wb > 0);
    CAPTURE(t_cmd, t_wb);
    CHECK(f.stats.load_hits == 1);
    CHECK(f.stats.external_memory_reads == reads_before);  // no new external read on a hit
    // Meta pop@C, the coalescer elects and matches and the cache accepts at
    // C+3, its act wins the array command rank and is granted at C+3+4, the
    // array writes the lanes BEATS+3 cycles after that grant, and the gather
    // file's pick plus its value-store read follow.
    constexpr int64_t kBeats = 1;   // the fixture's degenerate one-beat network
    CHECK(t_wb - t_cmd ==
          static_cast<int64_t>(LSU_COAL_ELECTION_CYCLES) + 1 +
              static_cast<int64_t>(L1_CLIENT_GRANT_LATENCY_CYCLES) + kBeats +
              static_cast<int64_t>(L1_ARRAY_RESULT_TRAIL_CYCLES) +
              static_cast<int64_t>(LSU_GATHER_WB_REQUEST_CYCLES));
}

// ============================================================================
// C3 — uncoalesced load: 32 distinct lines → 32 single-lane line requests
// (leader election matches only each lane's own line). Confirms the
// one-cmd-per-cycle cadence.
// ============================================================================
TEST_CASE("RefMem C3: scattered load serializes one cache cmd per client cadence",
          "[reftrace][memory][C3]") {
    MemFix f(/*num_mshrs=*/32);
    std::array<uint32_t, WARP_SIZE> addrs{};
    for (uint32_t i = 0; i < WARP_SIZE; ++i) addrs[i] = i * LINE_SIZE * 100;  // distinct lines
    f.inject_load(0, 6, addrs);

    // Successive groups of ONE entry are paced by the CLIENT FACE, not by the
    // election: the successor's ELECT/MATCH pair ran in the shadow of the
    // predecessor's attempt, so the outcome edge only promotes it and the
    // group stands at OUTCOME+1 (rtl/core/lsu_coalescer.sv, THE SHADOW
    // ELECTION). Every group here is a distinct-line MISS, so each retires on
    // its ALLOCATE — one cycle ahead of a granted attempt — and the next
    // request stands LSU_COAL_ALLOC_OUTCOME_CYCLES + 1 cycles after its
    // predecessor's acceptance: five, against a granted group's six. A unit
    // that charged the granted latency to every attempt would read one cycle
    // wider per group here and identical everywhere else, which is what makes
    // this the row that pins the disposition-sensitive path. Take the cadence
    // over the first few misses, before the MSHR file — whose entries now live
    // to their own drains — becomes the binding resource.
    constexpr uint32_t kUnconstrainedMisses = 4;
    int64_t t_first_miss = -1, t_nth_miss = -1, t_all_miss = -1;
    for (uint32_t i = 0; i < 4000; ++i) {
        f.tick();
        if (t_first_miss < 0 && f.stats.load_misses >= 1) t_first_miss = static_cast<int64_t>(f.cycle);
        if (t_nth_miss < 0 && f.stats.load_misses >= kUnconstrainedMisses)
            t_nth_miss = static_cast<int64_t>(f.cycle);
        if (t_all_miss < 0 && f.stats.load_misses >= WARP_SIZE) { t_all_miss = static_cast<int64_t>(f.cycle); break; }
    }
    REQUIRE(t_first_miss > 0);
    REQUIRE(t_nth_miss > 0);
    REQUIRE(t_all_miss > 0);
    CAPTURE(t_first_miss, t_nth_miss, t_all_miss);
    CHECK(f.stats.unique_lines_histogram[WARP_SIZE - 1] == 1);  // one 32-line access
    CHECK(f.stats.total_line_requests == WARP_SIZE);            // 32 line requests
    CHECK(f.stats.load_misses == WARP_SIZE);    // 32 individual misses
    constexpr int64_t kGroupCadence = LSU_COAL_ALLOC_OUTCOME_CYCLES + 1;
    static_assert(kGroupCadence == 5,
                  "an alloc-only group turns over at five, the cache's own "
                  "allocate recurrence");
    CHECK(t_nth_miss - t_first_miss ==
          static_cast<int64_t>(kUnconstrainedMisses - 1) * kGroupCadence);
    // Past that the file fills and MSHR_FULL, not the coalescing unit, paces
    // the rest — the window an entry occupies now runs to its own drain.
    CHECK(t_all_miss - t_first_miss >
          static_cast<int64_t>(WARP_SIZE - 1) * kGroupCadence);
}

// ============================================================================
// C5 — store hit: write-through to the write buffer, no gather/writeback.
// ============================================================================
TEST_CASE("RefMem C5: store hit pushes write-through, no gather/writeback", "[reftrace][memory][C5]") {
    MemFix f(/*num_mshrs=*/4);

    // Warm line 512 via a load miss + fill, then drain.
    f.inject_load(0, 5, one_line(512));
    (void)drive_load(f, 0, 200);
    REQUIRE(f.gather_file.current_has_result());
    (void)f.gather_file.consume_result();
    for (uint32_t i = 0; i < 4; ++i) f.tick();

    const uint64_t writes_before = f.stats.external_memory_writes;

    // Store to the same (now-resident) line: hit -> write-through.
    f.inject_store(0, one_line(512));
    bool saw_wb_entry = false;
    for (uint32_t i = 0; i < 80; ++i) {
        f.tick();
        if (f.cache.write_buffer_size() > 0) saw_wb_entry = true;
        if (f.coal.is_idle() && f.cache.is_idle()) break;
    }
    CHECK(f.stats.store_hits == 1);
    CHECK(saw_wb_entry);                                   // a write-through was queued
    CHECK_FALSE(f.gather_file.current_busy(0));            // stores never use the gather buffer
    CHECK_FALSE(f.gather_file.current_has_result());
    CHECK(f.stats.external_memory_writes > writes_before); // write-through drained externally
}

// ============================================================================
// C6 — MSHR exhaustion: 5 distinct missing lines with only 4 MSHRs stalls.
// ============================================================================
TEST_CASE("RefMem C6: a 5th distinct miss stalls MSHR_FULL until a fill frees a slot",
          "[reftrace][memory][C6]") {
    MemFix f(/*num_mshrs=*/4);
    // 8 distinct lines in 8 DISTINCT direct-mapped sets against 4 MSHRs, so
    // the file is exhausted with margin however the group cadence and the
    // fills interleave. JUDGMENT CALL: with a 4KB / 128B direct-mapped cache
    // there are 32 sets, so set = (addr/128) % 32. Using (i%8)*LINE_SIZE keeps
    // the 8 lines in sets 0..7 with no aliasing — a naive stride like
    // (i%8)*LINE_SIZE*1000 would alias lines back into one set, so a line
    // conflict-evicts another and a later same-line lane re-fetches, inflating
    // external_memory_reads. The aliasing is a real cache behavior; here we
    // avoid it to isolate exhaustion.
    constexpr uint32_t kLines = 8;
    std::array<uint32_t, WARP_SIZE> addrs{};
    for (uint32_t i = 0; i < WARP_SIZE; ++i) addrs[i] = (i % kLines) * LINE_SIZE;
    f.inject_load(0, 6, addrs);

    bool saw_mshr_full = false;
    for (uint32_t i = 0; i < 400; ++i) {
        f.tick();
        if (f.cache.next_stall_reason() == CacheStallReason::MSHR_FULL) saw_mshr_full = true;
        if (f.gather_file.current_has_result()) break;
    }
    CAPTURE(f.stats.mshr_stall_cycles, f.stats.external_memory_reads);
    // 8 unique lines (multiple lanes alias each) → bucket[7] and 8 requests.
    CHECK(f.stats.unique_lines_histogram[kLines - 1] == 1);
    CHECK(f.stats.total_line_requests == kLines);
    CHECK(saw_mshr_full);                  // a later line's miss blocked on MSHR_FULL
    CHECK(f.stats.mshr_stall_cycles > 0);
    CHECK(f.stats.external_memory_reads == kLines);  // exactly the unique lines
}
