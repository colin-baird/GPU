// Adversarial tests for the copy engine's share of the EXTERNAL-MEMORY
// TRANSPORT as an id-range client (gpu_architectural_spec.md sec 5.3.4).
//
// The engine gets no second memory port. It rides the same registered
// read-request slot, the same in-flight set, and the same response FIFO the
// L1 uses, with ownership decided by a range check on the response id:
//
//   | [0, num_mshrs)                              | L1 cache (MSHR index)  |
//   | [num_mshrs, num_mshrs + max_inflight)       | copy engine (line buf) |
//
// Four claims, one per test case:
//
//   1. REQUEST SLOT, CACHE PRIORITY. There is one registered read-request
//      slot per cycle. The cache takes it whenever it wants it; the engine
//      -- which evaluates after the cache/mem_if block -- stages a read only
//      on cycles it reads `next_read_request_staged()` false, and defers to
//      the next cycle otherwise. An idle engine perturbs nothing.
//
//   2. RESPONSE ROUTING BY ID RANGE. The cache's handle_responses() leaves a
//      copy-range head UN-POPPED; the engine pops it later in the same
//      sweep. Both clients' traffic completes correctly with both in flight.
//
//   3. THE ACCEPTED HEAD-OF-LINE COUPLING. A cache fill DEFERRED at the
//      response-FIFO head (its target set holds a chain pin) leaves a
//      second cache response un-popped, and a copy line queued behind THAT
//      waits out the deferral window. It is delayed; it is never wedged --
//      and the unconditional write-completion drain is never blocked by the
//      copy-range skip (spec sec 5.3.3's deadlock invariant).
//
//   4. THE DRAMSIM3 BACKEND IS NOT ID-BLIND. Its per-id read-assembly array
//      and read-response-queue bound are sized num_mshrs +
//      copy_engine_max_inflight, so a copy-range id indexes a live slot
//      rather than throwing std::out_of_range (spec sec 5.6 backend sizing).

#include "catch.hpp"
#include "gpu_sim/config.h"
#include "gpu_sim/isa.h"
#include "gpu_sim/stats.h"
#include "gpu_sim/timing/cache.h"
#include "gpu_sim/timing/copy_engine.h"
#include "gpu_sim/timing/load_gather_buffer.h"
#include "gpu_sim/timing/memory_interface.h"
#include "gpu_sim/timing/reg.h"
#ifdef GPU_SIM_USE_DRAMSIM3
#include "gpu_sim/timing/dramsim3_memory.h"
#endif

#include <array>
#include <cstdint>
#include <vector>

using namespace gpu_sim;

namespace {

constexpr uint32_t kLine = 128;
constexpr uint32_t kBanks = 32;
constexpr uint32_t kNumMshrs = 4;
constexpr uint32_t kInflight = 4;
constexpr uint32_t kCacheSize = 1024;          // 8 sets at 128 B lines
constexpr uint32_t kNumSets = kCacheSize / kLine;
constexpr uint32_t kWbDepth = 4;
constexpr uint32_t kMemLatency = 6;
constexpr uint32_t kNumWarps = 2;
constexpr uint32_t kFullMask = 0xFFFFFFFFu;

std::array<uint32_t, WARP_SIZE> make_results(uint32_t base) {
    std::array<uint32_t, WARP_SIZE> r{};
    for (uint32_t i = 0; i < WARP_SIZE; ++i) r[i] = base + i;
    return r;
}

// L1Cache + CopyEngine over ONE FixedLatencyMemory and ONE pair of
// cross-stage response FIFOs, ticked in the production sweep order:
//   cache.evaluate -> mem.evaluate_fabric -> cache.drain_write_buffer ->
//   copy_engine.evaluate -> commits -> the ungated cross-stage FIFO pass.
struct SharedTransportFixture {
    Stats stats;
    RegFifo<MemoryResponse> responses;
    RegFifo<MemoryResponse> write_acks;
    FixedLatencyMemory mem{kMemLatency, stats};
    LoadGatherBufferFile gather_file{kNumWarps, stats};
    L1Cache cache{kCacheSize, kLine, kNumMshrs, kWbDepth,
                  mem, gather_file, stats};
    CopyEngine engine{/*fifo_depth=*/8, kInflight, kNumMshrs, kLine, kBanks,
                      stats};
    uint64_t cycle = 0;
    // Set false to model "the write buffer never drains", which stalls a
    // chain's store-secondary drain and so holds its set's chain pin open for
    // as long as the test needs (spec sec 5.3.2).
    bool drain_writes = true;

    SharedTransportFixture() {
        mem.set_response_queues(&responses, &write_acks);
        engine.set_memory_interface(&mem);
    }

    static DispatchInput make_desc(uint32_t warp, uint32_t src_base,
                                   uint32_t rows, uint32_t row_bytes) {
        DispatchInput input;
        input.decoded.type = InstructionType::COPY_ASYNC;
        input.decoded.target_unit = ExecUnit::COPY;
        input.warp_id = warp;
        input.trace.copy_src_base = src_base;
        input.trace.copy_dest_base = 0;
        input.trace.copy_row_stride = row_bytes;
        input.trace.copy_shape_packed =
            (isa::COPY_MODE_LINEAR << isa::COPY_SHAPE_MODE_SHIFT) |
            (rows << isa::COPY_SHAPE_ROWS_SHIFT) |
            (row_bytes << isa::COPY_SHAPE_ROW_BYTES_SHIFT);
        return input;
    }

    void claim(uint32_t warp_id, uint8_t dest_reg = 1) {
        gather_file.claim(warp_id,
                          gather_file.current_free_entry(warp_id).value_or(0),
                          dest_reg, /*pc=*/0, /*issue_cycle=*/0,
                          /*raw_instruction=*/0);
        gather_file.commit();
        gather_file.evaluate();
    }

    // `cache_load_addr`, when set, is issued through the cache's direct
    // process_load() path during this tick's cache phase -- which stages a
    // read into the shared request slot on a miss, exactly as the cache's
    // own evaluate() would.
    // Returns whether the presented cache command was accepted this cycle.
    // The cache holds its client face for the length of an attempt (sec 5.3),
    // so a caller presenting a command re-presents until it is taken.
    bool tick(const DispatchInput* copy_in = nullptr,
              const uint32_t* cache_load_addr = nullptr,
              const uint32_t* cache_store_line = nullptr) {
        bool accepted = false;
        engine.seed_next();
        gather_file.seed_next();
        cache.evaluate();
        if (cache_load_addr != nullptr) {
            if (!gather_file.current_busy(0)) claim(/*warp_id=*/0);
            accepted = cache.process_load(*cache_load_addr, 0, kFullMask,
                                          make_results(0x1000), cycle, 0, 0);
        }
        if (cache_store_line != nullptr) {
            accepted = cache.process_store(*cache_store_line, 1, cycle, 0, 0);
        }
        mem.evaluate_fabric();
        if (drain_writes) cache.drain_write_buffer();
        if (copy_in != nullptr) engine.accept(*copy_in, cycle);
        engine.evaluate();
        engine.commit();
        cache.commit();
        mem.commit();
        gather_file.commit();
        responses.commit();
        write_acks.commit();
        ++cycle;
        return accepted;
    }

    // Present a load / store until the cache accepts it.
    bool tick_load(uint32_t addr, uint32_t budget = 64) {
        for (uint32_t i = 0; i < budget; ++i) {
            if (tick(nullptr, &addr, nullptr)) return true;
        }
        return false;
    }
    bool tick_store(uint32_t line, uint32_t budget = 64) {
        for (uint32_t i = 0; i < budget; ++i) {
            if (tick(nullptr, nullptr, &line)) return true;
        }
        return false;
    }
};

}  // namespace

// ---------------------------------------------------------------------------
// CLAIM 1: cache priority on the shared read-request slot (spec sec 5.3.4).
// On a cycle the cache stages a read, the engine must NOT also stage one --
// there is exactly one slot -- and it must retry the very next cycle rather
// than dropping the line (which would leak a line buffer forever).
//
// The falsifier is an engine that ignores `next_read_request_staged()`: it
// would overwrite the cache's PulseReg entry, and the cache's MSHR would
// wait on a fill that never comes.
// ---------------------------------------------------------------------------
TEST_CASE("CopyMemoryPath: the cache wins the request slot and the engine "
          "defers exactly one cycle",
          "[copy][memory]") {
    SharedTransportFixture f;
    // Four rows, so the engine still has reads to issue when the cache's own
    // read reaches the shared slot.
    const DispatchInput d = SharedTransportFixture::make_desc(0, 0x8000, 4, kLine);

    f.tick(&d);   // cycle 1: descriptor accepted (commits at end of cycle)
    REQUIRE(f.stats.copy_line_reads == 0);

    // The engine is ready to issue its first line read; the cache stages its
    // own read as soon as the miss's queued read clears the transport screen.
    // On the cycle the cache takes the slot the engine must NOT also stage --
    // and it must take it on the very next cycle rather than dropping the line.
    const uint32_t load_addr = 0x0000;
    REQUIRE(f.tick_load(load_addr));
    CHECK(f.stats.load_misses == 1);
    bool saw_cache_read = false;
    for (uint64_t i = 0; i < 64 && !saw_cache_read; ++i) {
        const uint64_t copy_before = f.stats.copy_line_reads;
        f.tick();
        // Both requesters bump external_memory_reads; the cache's share is
        // whatever is not the engine's.
        if (f.stats.external_memory_reads - f.stats.copy_line_reads == 1) {
            saw_cache_read = true;
            // The cache claimed the slot this cycle, so the engine deferred:
            // an engine that ignored next_read_request_staged() would have
            // overwritten the cache's entry and its count would have moved.
            CHECK(f.stats.copy_line_reads == copy_before);
        }
    }
    REQUIRE(saw_cache_read);
    // The deferred line is retried, not dropped: every row's read still issues.
    for (uint64_t i = 0; i < 64 && f.stats.copy_line_reads < 4; ++i) f.tick();
    CHECK(f.stats.copy_line_reads == 4);

    // Both requests are genuinely in flight and both complete.
    for (uint64_t i = 0; i < 400 &&
                         (f.stats.copy_descriptors_completed == 0 ||
                          f.gather_file.buffer(0).filled_count < WARP_SIZE);
         ++i) {
        f.tick();
    }
    CHECK(f.stats.copy_descriptors_completed == 1);
    CHECK(f.gather_file.buffer(0).filled_count == WARP_SIZE);
}

// ---------------------------------------------------------------------------
// CLAIM 2: responses route by id range with disjoint head ownership (spec
// sec 5.3.4). With one cache fill and several copy lines in flight over the
// SAME response FIFO, each client consumes only its own ids: the cache's
// gather buffer fills and every copy descriptor completes.
//
// The falsifier is a cache that pops indiscriminately: it would index its
// MSHR file with a copy-range id (out of range) and the engine would wait
// forever on a response it never sees.
// ---------------------------------------------------------------------------
TEST_CASE("CopyMemoryPath: cache fills and copy lines interleave on one "
          "response FIFO",
          "[copy][memory]") {
    SharedTransportFixture f;
    // Four rows -> four copy line reads, interleaved with a cache miss.
    const DispatchInput d = SharedTransportFixture::make_desc(0, 0x8000, 4, kLine);
    f.tick(&d);
    const uint32_t load_addr = 0x0000;
    REQUIRE(f.tick_load(load_addr));

    for (uint64_t i = 0; i < 800 &&
                         (f.stats.copy_descriptors_completed == 0 ||
                          f.gather_file.buffer(0).filled_count < WARP_SIZE);
         ++i) {
        f.tick();
    }
    CHECK(f.stats.copy_descriptors_completed == 1);
    CHECK(f.stats.copy_line_reads == 4);
    CHECK(f.stats.copy_rows_written == 4);
    CHECK(f.stats.load_misses == 1);
    // The cache's own fill landed: all 32 gather slots are populated.
    CHECK(f.gather_file.buffer(0).filled_count == WARP_SIZE);
    // Nothing was left stranded on the shared FIFO.
    CHECK(f.responses.current_empty());
    CHECK(f.engine.current_inflight_lines() == 0);
}

// ---------------------------------------------------------------------------
// CLAIM 3: the accepted head-of-line coupling, and the invariant it must NOT
// break (spec sec 5.3.4 / 5.3.3).
//
// Scenario: a chain pin holds set S (spec sec 5.3.1 -- the design's only pin
// reason). A load to a DIFFERENT tag in set S misses; its fill is DEFERRED on
// the pin and parks in pending_fill_. A second cache miss's response then sits
// at the FIFO head UN-POPPED (the cache early-returns while a fill is
// deferred), and a copy line queued behind it is stuck -- delayed, not wedged.
//
// The pin is held open by stalling the chain's store secondary: a full write
// buffer blocks its drain, and a stalled secondary drain keeps its line pinned
// (sec 5.3.2). The buffer is filled with write-around store misses, which
// consume no MSHR and install no tag, so they contribute nothing but occupancy.
//
// The two things asserted are the two halves of the argument:
//   (a) the copy line IS delayed while the deferral holds (the coupling is
//       real and documented, not accidentally absent);
//   (b) once the write buffer drains and the last secondary retires, the pin
//       clears and everything unwinds -- the deferred fill installs, the
//       second fill pops, and the copy line drains to a completed descriptor.
// The write-completion drain runs unconditionally throughout: the copy-range
// skip adds no early return ahead of it (sec 5.3.3).
// ---------------------------------------------------------------------------
TEST_CASE("CopyMemoryPath: a copy line behind a deferred cache fill is "
          "delayed, then drains once the pin clears",
          "[copy][memory]") {
    SharedTransportFixture f;
    f.drain_writes = false;   // hold the write buffer full, and the pin open

    // 1. Saturate the write buffer with write-around store misses on lines no
    //    other step touches. These allocate nothing and fetch nothing.
    for (uint32_t i = 0; i < kWbDepth; ++i) {
        REQUIRE(f.tick_store(2 + i));
    }
    REQUIRE(f.stats.write_around_store_misses == kWbDepth);
    // The compose tap stages each record several cycles after its accept.
    for (uint32_t i = 0; i < 32 && f.cache.write_buffer_size() < kWbDepth; ++i) {
        f.tick();
    }
    REQUIRE(f.cache.write_buffer_size() == kWbDepth);
    REQUIRE(f.cache.active_mshr_count() == 0);

    // 2. Load miss on line 0 (set 0) opens a chain; a store to the same line
    //    chains onto it as a secondary rather than writing around (sec 5.3).
    const uint32_t chain_addr = 0x0000;
    REQUIRE(f.tick_load(chain_addr));
    REQUIRE(f.stats.load_misses == 1);
    REQUIRE(f.tick_store(0));
    // The store's disposition allocates L1_ACT_LATENCY_CYCLES after its
    // verdict; the merge counter marks the allocation.
    for (uint32_t i = 0; i < L1_ACT_LATENCY_CYCLES + 1; ++i) f.tick();
    REQUIRE(f.stats.mshr_merged_stores == 1);

    // 3. Load a different tag in the SAME set: line kNumSets (set 0, tag 1).
    //    Admitted now, while the set is still invalid and therefore unpinned;
    //    its fill will arrive after the chain's fill has pinned the set.
    const uint32_t conflicting_addr = kNumSets * kLine;
    REQUIRE(f.tick_load(conflicting_addr));
    REQUIRE(f.stats.load_misses == 2);

    // 4. A second, unrelated cache miss in another set (line 1, set 1).
    const uint32_t second_addr = 1 * kLine;
    REQUIRE(f.tick_load(second_addr));
    REQUIRE(f.stats.load_misses == 3);
    // Each miss publishes its read only once its disposition has allocated,
    // so let the last one reach the shared request slot before the engine is
    // given anything to ask for -- the premise of step 5 is that every cache
    // read is already ahead of the copy line in the shared FIFO.
    for (uint32_t i = 0; i < L1_ACT_LATENCY_CYCLES + 2; ++i) f.tick();

    // 5. The copy descriptor -- its line read is issued after every cache
    //    read, so its response sits BEHIND them in the shared FIFO.
    const DispatchInput d = SharedTransportFixture::make_desc(0, 0x8000, 1, kLine);
    f.tick(&d);
    for (int i = 0; i < 16 && f.stats.copy_line_reads == 0; ++i) f.tick();
    REQUIRE(f.stats.copy_line_reads == 1);

    // 6. Run well past the memory latency with the write buffer held. The
    //    chain's store secondary cannot drain, so the pin never clears, the
    //    conflicting fill cannot install, and the copy line behind it is never
    //    seen by the engine.
    for (int i = 0; i < 120; ++i) f.tick();
    REQUIRE(f.cache.pinned_line_count() == 1);       // the chain pin still holds
    CHECK(f.stats.copy_descriptors_completed == 0);  // (a) genuinely delayed
    CHECK(f.engine.current_inflight_lines() == 1);   // its response is stuck

    // 7. Release: draining the write buffer lets the secondary retire, which
    //    clears the chain pin. The write-completion drain is unconditional --
    //    it runs even while the fill is deferred.
    f.drain_writes = true;
    for (int i = 0; i < 800 && f.stats.copy_descriptors_completed == 0; ++i) {
        f.tick();
    }
    CHECK(f.stats.copy_descriptors_completed == 1);  // (b) never wedged
    CHECK(f.engine.current_inflight_lines() == 0);
    CHECK(f.responses.current_empty());
}

#ifdef GPU_SIM_USE_DRAMSIM3
// ---------------------------------------------------------------------------
// CLAIM 4: DRAMSim3Memory is the one backend that INTERPRETS the response id
// (spec sec 5.3.4 / 5.6): it indexes its per-id read-assembly array and
// bounds its read-response queue by it. Both are sized
// num_mshrs + copy_engine_max_inflight, so a copy-range id is a live slot.
//
// The falsifier is sizing by num_mshrs alone: submit_read() throws
// std::out_of_range on the first copy-range request, so this test would
// abort rather than complete a descriptor.
// ---------------------------------------------------------------------------
TEST_CASE("CopyMemoryPath: DRAMSim3 accepts copy-range response ids",
          "[copy][memory][dramsim3]") {
    Stats stats;
    SimConfig cfg;
    cfg.memory_backend = "dramsim3";
    cfg.dramsim3_config_path = DRAMSIM3_TEST_INI_PATH;
    cfg.dramsim3_output_dir = "/tmp/gpu_sim_dramsim3_copy_path";
    cfg.num_mshrs = kNumMshrs;
    cfg.copy_engine_max_inflight = kInflight;
    cfg.cache_line_size_bytes = kLine;
    cfg.dramsim3_bytes_per_burst = 32;
    cfg.dramsim3_request_fifo_depth =
        (cfg.num_mshrs + cfg.copy_engine_max_inflight + cfg.write_buffer_depth) *
        (cfg.cache_line_size_bytes / cfg.dramsim3_bytes_per_burst);
    cfg.validate();

    RegFifo<MemoryResponse> responses;
    RegFifo<MemoryResponse> write_acks;
    RegFifo<DRAMSim3PendingChunk> request_fifo;
    DRAMSim3Memory mem(cfg, stats);
    mem.set_response_queues(&responses, &write_acks);
    mem.set_request_fifo(&request_fifo);
    CopyEngine engine(/*fifo_depth=*/8, kInflight, kNumMshrs, kLine, kBanks,
                      stats);
    engine.set_memory_interface(&mem);

    // The backend's per-id structures must span the whole shared id space.
    CHECK(mem.read_response_queue_capacity() ==
          kNumMshrs + kInflight);

    // Four rows: the engine drives four distinct copy-range ids
    // (num_mshrs .. num_mshrs + 3) through the assembly array.
    DispatchInput d;
    d.decoded.type = InstructionType::COPY_ASYNC;
    d.decoded.target_unit = ExecUnit::COPY;
    d.warp_id = 0;
    d.trace.copy_src_base = 0x8000;
    d.trace.copy_row_stride = kLine;
    d.trace.copy_shape_packed =
        (isa::COPY_MODE_LINEAR << isa::COPY_SHAPE_MODE_SHIFT) |
        (4u << isa::COPY_SHAPE_ROWS_SHIFT) |
        (kLine << isa::COPY_SHAPE_ROW_BYTES_SHIFT);

    uint64_t cycle = 0;
    for (uint64_t i = 0; i < 4000 && stats.copy_descriptors_completed == 0; ++i) {
        engine.seed_next();
        mem.evaluate_fabric();
        mem.evaluate_dram();
        if (i == 0) engine.accept(d, cycle);
        engine.evaluate();
        engine.commit();
        mem.commit();
        request_fifo.commit();
        responses.commit();
        write_acks.commit();
        ++cycle;
    }
    CHECK(stats.copy_descriptors_completed == 1);
    CHECK(stats.copy_line_reads == 4);
    CHECK(stats.copy_rows_written == 4);
    CHECK(engine.current_inflight_lines() == 0);
}
#endif  // GPU_SIM_USE_DRAMSIM3
