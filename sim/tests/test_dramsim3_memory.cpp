#include "catch.hpp"
#include "gpu_sim/timing/cache.h"
#include "gpu_sim/timing/dramsim3_memory.h"
#include "gpu_sim/timing/load_gather_buffer.h"
#include "gpu_sim/config.h"
#include "gpu_sim/stats.h"

#include <array>
#include <cstdint>
#include <deque>
#include <set>
#include <vector>

#ifndef DRAMSIM3_TEST_INI_PATH
#error "DRAMSIM3_TEST_INI_PATH must be defined by the build system"
#endif

using namespace gpu_sim;

namespace {

constexpr uint32_t MAX_EVALUATES = 200000;

// Build a SimConfig that selects the DE-10 Nano DDR3 model and slots a
// fresh DRAMSim3 output dir per test so multiple cases don't collide.
SimConfig make_dramsim3_config(uint32_t num_mshrs = 4,
                               const char* tag = "default") {
    SimConfig c;
    c.memory_backend       = "dramsim3";
    c.dramsim3_config_path = DRAMSIM3_TEST_INI_PATH;
    c.dramsim3_output_dir  = std::string("/tmp/gpu_sim_dramsim3_test_") + tag;
    c.num_mshrs            = num_mshrs;
    c.fpga_clock_mhz       = 150.0;
    c.dram_clock_mhz       = 400.0;
    c.cache_line_size_bytes      = 128;
    c.dramsim3_bytes_per_burst   = 32;
    // Generous so step 6 never backpressures, and >= the validated minimum
    // (num_mshrs + copy_engine_max_inflight + write_buffer_depth) *
    // chunks_per_line for every num_mshrs this helper is called with.
    c.dramsim3_request_fifo_depth = 128;
    c.validate();
    return c;
}

// A small fixture that owns the local cross-stage RegFifos and commits them
// in lockstep with the backend. Mirrors the cross-stage-FIFO fixture pattern
// (the `commit_mem_fifos()` helper in test_cache.cpp): a test that bypasses
// the TimingModel sweep must drive the dedicated cross-stage commit pass
// itself, so the fabric→DRAM CDC latency the FIFO presents materializes here
// too.
struct MemFixture {
    RegFifo<MemoryResponse> responses;
    RegFifo<MemoryResponse> write_acks;
    RegFifo<DRAMSim3PendingChunk> request_fifo;
    DRAMSim3Memory mem;

    MemFixture(const SimConfig& cfg, Stats& stats) : mem(cfg, stats) {
        mem.set_response_queues(&responses, &write_acks);
        mem.set_request_fifo(&request_fifo);
    }

    // One full cycle: evaluate both halves, commit the backend's
    // registered state, then commit the cross-stage FIFOs (the latter is
    // TimingModel::commit_cross_stage_fifos in production).
    void tick() {
        mem.evaluate_fabric();
        mem.evaluate_dram();
        mem.commit();
        commit_cross_stage();
    }

    void commit_cross_stage() {
        request_fifo.commit();
        responses.commit();
        write_acks.commit();
    }
};

// Consume one response / write-ack by reading current_*_front and staging a
// pop on the TimingModel-owned cross-stage RegFifos. The pop applies at the
// next commit_cross_stage().
MemoryResponse pop_response(MemFixture& f) {
    MemoryResponse r = f.mem.current_response_front();
    f.mem.stage_response_pop();
    return r;
}
MemoryResponse pop_write_ack(MemFixture& f) {
    MemoryResponse r = f.mem.current_write_ack_front();
    f.mem.stage_write_ack_pop();
    return r;
}

// Pump until either `mem.next_has_response()` or a hard cap. Returns the
// number of fabric cycles elapsed.
uint32_t pump_until_response(MemFixture& f) {
    uint32_t n = 0;
    while (!f.mem.next_has_response() && n < MAX_EVALUATES) {
        f.tick();
        ++n;
    }
    return n;
}

// Pump until every in-flight operation has produced a response (or a hard
// cap). Does NOT drain the response queue — that's the caller's job,
// since `is_idle()` requires the response queue to be empty too.
uint32_t pump_until_drained(MemFixture& f) {
    uint32_t n = 0;
    while (f.mem.in_flight_count() > 0 && n < MAX_EVALUATES) {
        f.tick();
        ++n;
    }
    return n;
}

} // namespace

TEST_CASE("DRAMSim3Memory: constructs with the DE-10 Nano .ini",
          "[dramsim3_memory]") {
    Stats stats;
    SimConfig cfg = make_dramsim3_config(4, "construct");
    MemFixture f(cfg, stats);
    auto& mem = f.mem;

    CHECK(mem.chunks_per_line() == 4u);     // 128 / 32
    CHECK(mem.is_idle());
    CHECK(mem.in_flight_count() == 0u);
    CHECK(mem.response_count() == 0u);
}

TEST_CASE("DRAMSim3Memory: chunk reassembly emits one response per line",
          "[dramsim3_memory]") {
    Stats stats;
    SimConfig cfg = make_dramsim3_config(4, "chunkreassembly");
    MemFixture f(cfg, stats);
    auto& mem = f.mem;

    constexpr uint32_t LINE_ADDR = 0x10;
    constexpr uint32_t MSHR_ID   = 2;
    REQUIRE(mem.submit_read(LINE_ADDR, MSHR_ID));
    // submit_read stages into read_assembly_.next_mut(); the
    // in_flight_count() committed read becomes 1 only after the backend's
    // commit() flips current_ = next_.
    f.mem.commit();
    f.commit_cross_stage();
    CHECK(mem.in_flight_count() == 1u);

    const uint32_t cycles = pump_until_response(f);
    REQUIRE(mem.next_has_response());

    // A 128 B line moves as 4 BL8 transactions over a 32-bit DDR3 bus.
    // Each BL8 occupies 4 tCK of data-bus time (8 beats / 2 beats-per-tCK).
    // So the data bus alone consumes 4 x 4 = 16 tCK, regardless of CAS or
    // ACT scheduling — the response cannot arrive sooner than that.
    CHECK(mem.dram_ticks() >= 16u);
    CHECK(cycles > 0u);

    auto resp = pop_response(f);
    f.commit_cross_stage();  // apply the staged pop
    CHECK(resp.line_addr == LINE_ADDR);
    CHECK(resp.mshr_id   == MSHR_ID);
    CHECK_FALSE(resp.is_write);

    // Exactly one response — no duplicates from chunk reassembly.
    CHECK_FALSE(mem.next_has_response());
    CHECK(stats.external_memory_reads == 1u);
}

TEST_CASE("DRAMSim3Memory: 8 reads with distinct mshr_ids each return once",
          "[dramsim3_memory]") {
    Stats stats;
    SimConfig cfg = make_dramsim3_config(8, "mshrmux");
    MemFixture f(cfg, stats);
    auto& mem = f.mem;

    constexpr uint32_t N = 8;
    for (uint32_t i = 0; i < N; ++i) {
        const uint32_t line_addr = 0x100 + i * 4;  // disjoint lines
        REQUIRE(mem.submit_read(line_addr, i));
    }
    // Commit so read_assembly_'s next_ pushes flip into current_; also commit
    // cross-stage to publish the staged chunk pushes onto
    // request_fifo_.current() for the DRAM half's next-tick consumption.
    f.mem.commit();
    f.commit_cross_stage();
    CHECK(mem.in_flight_count() == N);

    pump_until_drained(f);

    std::set<uint32_t> seen_mshrs;
    std::set<uint32_t> seen_lines;
    while (mem.next_has_response()) {
        auto r = pop_response(f);
        f.commit_cross_stage();
        CHECK_FALSE(r.is_write);
        CHECK(seen_mshrs.insert(r.mshr_id).second);
        seen_lines.insert(r.line_addr);
    }
    CHECK(seen_mshrs.size() == N);
    CHECK(seen_lines.size() == N);
    CHECK(mem.is_idle());
}

TEST_CASE("DRAMSim3Memory: two concurrent reads of one line both complete "
          "(waiter-list merge)",
          "[dramsim3_memory]") {
    // Regression: a single-id chunk->requester map would let the second
    // in-flight read of a chunk overwrite the first waiter's entry, so one
    // requester's assembly never completes and its warp parks forever
    // (reachable from matmul_shared's ragged-K tail at K=64 under dramsim3:
    // two 64-B descriptor rows in one line). The map instead holds a waiter
    // list, so duplicate in-flight reads merge memory-side: one DRAM
    // transaction, every waiter satisfied when it completes. Ids straddle
    // the cache/copy-engine ranges deliberately (num_mshrs = 4 here, so 2 is
    // a cache id and 6 an engine id).
    Stats stats;
    SimConfig cfg = make_dramsim3_config(4, "sameline");
    MemFixture f(cfg, stats);
    auto& mem = f.mem;

    constexpr uint32_t LINE_ADDR = 0x200;
    REQUIRE(mem.submit_read(LINE_ADDR, 2));
    REQUIRE(mem.submit_read(LINE_ADDR, 6));
    f.mem.commit();
    f.commit_cross_stage();
    CHECK(mem.in_flight_count() == 2u);

    pump_until_drained(f);

    std::set<uint32_t> seen_mshrs;
    uint32_t responses = 0;
    while (mem.next_has_response()) {
        auto r = pop_response(f);
        f.commit_cross_stage();
        CHECK_FALSE(r.is_write);
        CHECK(r.line_addr == LINE_ADDR);
        CHECK(seen_mshrs.insert(r.mshr_id).second);
        ++responses;
    }
    CHECK(responses == 2u);
    CHECK(seen_mshrs == std::set<uint32_t>{2u, 6u});
    CHECK(mem.is_idle());
}

TEST_CASE("DRAMSim3Memory: external-read-latency counters track completed reads only",
          "[dramsim3_memory]") {
    // The DRAMSim3 backend measures each completed read's fabric-cycle latency
    // (fabric_cycle_ - submit_cycle) into Stats::external_read_latency_total and
    // bumps _count once per read (see on_read_complete). Writes retire on the
    // write-ack channel and must not touch the read-latency counters. This is
    // the DRAMSim3 half of the counter-arithmetic coverage; the FixedLatency
    // half lives in test_timing_components.cpp.
    Stats stats;
    SimConfig cfg = make_dramsim3_config(8, "readlatency");
    MemFixture f(cfg, stats);
    auto& mem = f.mem;

    constexpr uint32_t N = 6;
    for (uint32_t i = 0; i < N; ++i) {
        REQUIRE(mem.submit_read(0x400 + i * 0x40, i));  // distinct lines
    }
    REQUIRE(mem.submit_write(0x800));  // a write must not move the read counters
    f.mem.commit();
    f.commit_cross_stage();

    pump_until_drained(f);
    // Drain both channels so the run is well-formed.
    while (mem.next_has_response()) {
        pop_response(f);
        f.commit_cross_stage();
    }
    while (mem.current_has_write_ack()) {
        pop_write_ack(f);
        f.commit_cross_stage();
    }

    // Exactly N reads contributed; the write did not.
    CHECK(stats.external_read_latency_count == N);
    CHECK(stats.external_memory_reads == N);
    CHECK(stats.external_memory_writes == 1u);

    // Every completed read contributes a positive fabric-cycle latency, so the
    // total is at least the count, and the mean is a believable DDR3 latency
    // (tens of fabric cycles — far below this sanity ceiling).
    REQUIRE(stats.external_read_latency_total >= stats.external_read_latency_count);
    const double mean = static_cast<double>(stats.external_read_latency_total) /
                        static_cast<double>(stats.external_read_latency_count);
    CHECK(mean > 0.0);
    CHECK(mean < 1000.0);
}

TEST_CASE("DRAMSim3Memory: sequential reads complete faster than thrashing strided reads",
          "[dramsim3_memory]") {
    auto run_pattern = [](const std::vector<uint32_t>& line_addrs,
                          const char* tag) {
        Stats stats;
        SimConfig cfg = make_dramsim3_config(
            static_cast<uint32_t>(line_addrs.size()), tag);
        MemFixture f(cfg, stats);

        for (uint32_t i = 0; i < line_addrs.size(); ++i) {
            REQUIRE(f.mem.submit_read(line_addrs[i], i));
        }
        // Commit so the staged read_assembly_ writes / FIFO pushes land
        // in current_ before the DRAM half observes them.
        f.mem.commit();
        f.commit_cross_stage();
        return pump_until_drained(f);
    };

    constexpr uint32_t N = 8;

    // Sequential: consecutive cache lines. With OPEN_PAGE policy these
    // typically share row buffers and a small handful of banks, so the
    // controller can stream through them with few row-activate cycles.
    std::vector<uint32_t> sequential;
    for (uint32_t i = 0; i < N; ++i) sequential.push_back(i);

    // Strided: huge line stride forces each access into a fresh row in a
    // bank that's likely just been used by a previous access — every
    // access pays the precharge + activate penalty.
    std::vector<uint32_t> strided;
    for (uint32_t i = 0; i < N; ++i) strided.push_back(i * 8192);

    const uint32_t seq_cycles = run_pattern(sequential, "seqlat");
    const uint32_t str_cycles = run_pattern(strided, "strlat");

    INFO("sequential cycles=" << seq_cycles
         << " strided cycles=" << str_cycles);
    CHECK(seq_cycles < str_cycles);
}

TEST_CASE("DRAMSim3Memory: phase accumulator tracks the fabric/DRAM clock ratio",
          "[dramsim3_memory]") {
    Stats stats;
    SimConfig cfg = make_dramsim3_config(4, "clockratio");
    cfg.fpga_clock_mhz = 150.0;
    cfg.dram_clock_mhz = 400.0;
    MemFixture f(cfg, stats);

    constexpr uint32_t FABRIC_CYCLES = 1000;
    for (uint32_t i = 0; i < FABRIC_CYCLES; ++i) f.tick();

    const double expected = FABRIC_CYCLES * (400.0 / 150.0);  // ~2666.667
    const long actual = static_cast<long>(f.mem.dram_ticks());
    CHECK(std::abs(actual - static_cast<long>(expected)) <= 1);
}

TEST_CASE("DRAMSim3Memory: idle goes true after drain; reset clears state",
          "[dramsim3_memory]") {
    Stats stats;
    SimConfig cfg = make_dramsim3_config(4, "idlereset");
    MemFixture f(cfg, stats);
    auto& mem = f.mem;

    REQUIRE(mem.submit_read(0x40, 0));
    REQUIRE(mem.submit_read(0x80, 1));
    // is_idle() reads committed state; commit before observing.
    f.mem.commit();
    f.commit_cross_stage();
    CHECK_FALSE(mem.is_idle());

    pump_until_drained(f);
    while (mem.next_has_response()) {
        (void)pop_response(f);
        f.commit_cross_stage();
    }
    CHECK(mem.is_idle());
    CHECK(mem.in_flight_count() == 0u);
    CHECK(mem.response_count() == 0u);
    CHECK(mem.request_fifo_size() == 0u);

    mem.set_next_read_request(0x90, 0);
    CHECK_FALSE(mem.is_idle());
    mem.commit();
    CHECK_FALSE(mem.is_idle());
    f.tick();
    pump_until_drained(f);
    while (mem.next_has_response()) { (void)pop_response(f); f.commit_cross_stage(); }
    CHECK(mem.is_idle());

    mem.set_next_write_request(0x91);
    CHECK_FALSE(mem.is_idle());
    mem.commit();
    CHECK_FALSE(mem.is_idle());
    f.tick();
    pump_until_drained(f);
    // Writes complete on the separate write-ack channel; is_idle() stays
    // false until the ack is drained.
    CHECK(mem.current_has_write_ack());
    while (mem.current_has_write_ack()) { (void)pop_write_ack(f); f.commit_cross_stage(); }
    CHECK(mem.is_idle());

    // Re-submit and reset mid-flight. After reset everything must be clear.
    REQUIRE(mem.submit_read(0x100, 0));
    REQUIRE(mem.submit_read(0x140, 1));
    REQUIRE(mem.submit_write(0x200));
    f.mem.commit();
    f.commit_cross_stage();
    CHECK(mem.in_flight_count() > 0u);

    mem.reset();
    // The backend reset clears the backend's enrolled Reg state; the
    // cross-stage RegFifos are TimingModel-owned (the local ones in the
    // fixture) and must be reset by the fixture.
    f.request_fifo.reset();
    f.responses.reset();
    f.write_acks.reset();
    CHECK(mem.is_idle());
    CHECK(mem.in_flight_count() == 0u);
    CHECK(mem.response_count() == 0u);
    CHECK(mem.request_fifo_size() == 0u);
    CHECK(mem.dram_ticks() == 0u);

    // After reset, the backend still functions: a fresh read drains.
    REQUIRE(mem.submit_read(0x300, 0));
    f.mem.commit();
    f.commit_cross_stage();
    pump_until_drained(f);
    REQUIRE(mem.next_has_response());
    auto r = pop_response(f);
    f.commit_cross_stage();
    CHECK(r.line_addr == 0x300u);
    CHECK(r.mshr_id   == 0u);
    CHECK_FALSE(r.is_write);
}

TEST_CASE("DRAMSim3Memory: worst-case cache traffic never drops requests",
          "[dramsim3_memory]") {
    // Architectural requirements under test:
    //   - The request FIFO is sized exactly to (num_mshrs + write_buffer_depth)
    //     * chunks_per_line — the worst-case in-flight chunk count the cache
    //     can hold against the backend at one instant. With the cache
    //     respecting submit_*'s bool return (drain_write_buffer pops only on
    //     success), the FIFO never overflows and no request is dropped.
    //   - The read response queue stays within `read_response_queue_capacity_`
    //     = num_mshrs + copy_engine_max_inflight, and the write-ack queue
    //     within `write_ack_queue_capacity_` = write_buffer_depth +
    //     write_commit_latency_tck + chunks_per_line (spec sec 5.6). Each is
    //     asserted at its push site in DRAMSim3Memory.
    //
    // Drives the backend at peak production: every cycle, allocate any free
    // MSHR for a fresh read AND attempt to drain one entry from a wb_depth-
    // deep "cache write buffer" of distinct lines. Distinct lines defeat
    // write_assembly collapsing so the bound is exercised, not bypassed.
    // Cache-side drain models the post-split L1Cache::handle_responses (at
    // most one write ack AND at most one read fill per cycle) and
    // L1Cache::drain_write_buffer (pop only when submit succeeds), so the only
    // thing bounding the backend's outstanding writes is the write region's
    // own backpressure -- which is what the write-ack queue bound rests on.
    Stats stats;
    SimConfig cfg = make_dramsim3_config(4, "stress");
    cfg.write_buffer_depth = 4;
    const uint32_t chunks_per_line =
        cfg.cache_line_size_bytes / cfg.dramsim3_bytes_per_burst;
    cfg.dramsim3_request_fifo_depth =
        (cfg.num_mshrs + cfg.copy_engine_max_inflight + cfg.write_buffer_depth) *
        chunks_per_line;
    cfg.validate();
    MemFixture f(cfg, stats);
    auto& mem = f.mem;

    constexpr uint32_t kReadsToIssue  = 256;
    constexpr uint32_t kWritesToIssue = 256;
    constexpr uint32_t kCycleCap      = 200000;

    std::vector<bool> mshr_busy(cfg.num_mshrs, false);
    uint32_t reads_submitted  = 0;
    uint32_t writes_submitted = 0;
    uint32_t reads_completed  = 0;
    uint32_t writes_completed = 0;
    uint32_t reads_dropped    = 0;
    uint32_t writes_dropped   = 0;
    uint32_t write_submit_rejected = 0;
    uint32_t read_submit_rejected  = 0;
    std::deque<uint32_t> write_buffer;  // models L1Cache::write_buffer_
    // Line addrs submitted but not yet acked-and-consumed — the backend's
    // outstanding-write set as this test model sees it. Every submit must
    // produce exactly one ack for exactly one of these.
    std::set<uint32_t> writes_in_flight;

    auto next_free_mshr = [&]() -> int {
        for (uint32_t i = 0; i < cfg.num_mshrs; ++i) {
            if (!mshr_busy[i]) return static_cast<int>(i);
        }
        return -1;
    };

    for (uint32_t cycle = 0; cycle < kCycleCap; ++cycle) {
        // Cache-side drain (post write-ack-channel split, equivalent of
        // L1Cache::handle_responses): consume at most one write ack and at
        // most one read fill per cycle, from the two separate channels.
        if (mem.current_has_write_ack()) {
            const auto ack = pop_write_ack(f);
            REQUIRE(ack.is_write);
            REQUIRE(writes_in_flight.erase(ack.line_addr) == 1u);
            ++writes_completed;
        }
        if (mem.current_has_response()) {
            const auto resp = pop_response(f);
            REQUIRE_FALSE(resp.is_write);
            REQUIRE(resp.mshr_id < cfg.num_mshrs);
            REQUIRE(mshr_busy[resp.mshr_id]);
            mshr_busy[resp.mshr_id] = false;
            ++reads_completed;
        }
        // is_idle() must stay false while any completion is queued.
        if (mem.write_ack_count() > 0u || mem.response_count() > 0u) {
            CHECK_FALSE(mem.is_idle());
        }

        // Issue one read into any free MSHR. The architecture guarantees the
        // request FIFO has room for a fresh read whenever an MSHR is free,
        // because the cache only ever has num_mshrs reads in flight; the
        // remaining (FIFO - num_mshrs * chunks_per_line) chunks are reserved
        // for writes which are bounded by the wb-depth credit.
        if (reads_submitted < kReadsToIssue) {
            const int slot = next_free_mshr();
            if (slot >= 0) {
                const uint32_t line_addr = 0x10000u + reads_submitted;
                const bool ok = mem.submit_read(line_addr,
                                                static_cast<uint32_t>(slot));
                if (ok) {
                    mshr_busy[slot] = true;
                    ++reads_submitted;
                } else {
                    ++read_submit_rejected;  // must remain 0
                }
            }
        }

        // Refill the model write buffer (cache stores), then drain at most one
        // entry to mem_if. Pop only on successful submit (architectural
        // contract — without this, writes leak into a silently-overflowing
        // FIFO).
        while (write_buffer.size() < cfg.write_buffer_depth &&
               (writes_submitted + write_buffer.size()) < kWritesToIssue) {
            write_buffer.push_back(0x40000u + writes_submitted +
                                   static_cast<uint32_t>(write_buffer.size()));
        }
        if (!write_buffer.empty()) {
            const uint32_t addr = write_buffer.front();
            if (mem.submit_write(addr)) {
                write_buffer.pop_front();
                writes_in_flight.insert(addr);
                ++writes_submitted;
            } else {
                ++write_submit_rejected;
            }
        }

        // Drive both halves and the cross-stage commit pass, so the staged
        // backend Reg mutations land in current_ and the staged FIFO
        // pushes/pops apply atomically each cycle.
        f.tick();

        if (reads_completed == kReadsToIssue &&
            writes_completed == kWritesToIssue &&
            reads_submitted == kReadsToIssue &&
            writes_submitted == kWritesToIssue) {
            break;
        }
    }

    // Architectural promise: every submitted request reached completion. No
    // silent drops. Reads and writes balance: nothing leaked.
    CHECK(reads_completed  == kReadsToIssue);
    CHECK(writes_completed == kWritesToIssue);
    CHECK(reads_dropped    == 0u);
    CHECK(writes_dropped   == 0u);

    // submit_read must NEVER be rejected — at most num_mshrs reads can be
    // outstanding, and the FIFO reserves space for them by construction.
    CHECK(read_submit_rejected == 0u);

    // submit_write may transiently reject when the cache pumps faster than
    // DRAM retires; the cache MUST then leave the entry in write_buffer and
    // retry next cycle (modeled above). Sanity: at peak load, this should
    // happen at least sometimes — otherwise we're not actually exercising
    // the bound, only the easy path.
    CHECK(write_submit_rejected > 0u);

    // Both completion queues stayed within their architectural bounds.
    CHECK(mem.max_observed_response_queue() <= mem.read_response_queue_capacity());
    CHECK(mem.max_observed_response_queue() > 0u);  // sanity: the test ran
    CHECK(mem.max_observed_write_ack_queue() <= mem.write_ack_queue_capacity());
    CHECK(mem.max_observed_write_ack_queue() > 0u);  // sanity: writes flowed

    // The backend is fully drained at the end.
    CHECK(mem.is_idle());
    CHECK(mem.in_flight_count() == 0u);
    CHECK(mem.request_fifo_size() == 0u);
}

TEST_CASE("DRAMSim3Memory + L1Cache: write-region saturation propagates to cache stall",
          "[dramsim3_memory]") {
    // End-to-end backpressure chain under DRAMSim3:
    //   DRAMSim3 write region full
    //     -> submit_write returns false
    //     -> L1Cache::drain_write_buffer pops only on success (write_buffer_
    //        stays at write_buffer_depth)
    //     -> L1Cache::process_store sees write_buffer full, sets stall_reason
    //        = WRITE_BUFFER_FULL, increments write_buffer_stall_cycles
    //
    // The remaining propagation (coalescing -> ldst -> scheduler -> warp trace
    // WAIT_L1_WRITE_BUFFER) is structural: each stage forwards `is_stalled()`
    // or its own busy bit unchanged. CoalescingUnit::evaluate early-returns on
    // cache.next_stalled(); LdStUnit::current_busy() returns !busy_ which stays high
    // when addr_gen_fifo is full; the warp scheduler's unit-ready check stalls
    // any LDST issuer; build_cycle_snapshot maps stall_reason ==
    // WRITE_BUFFER_FULL to WarpRestReason::WAIT_L1_WRITE_BUFFER (timing_model.cpp
    // ~line 597). Those mappings are 1-to-1 conditional forwards verified by
    // code review and by the existing cache-level test_cache.cpp:246; this
    // case exercises the part that is unique to step 8 — that DRAMSim3's
    // bool-return is properly observed by drain_write_buffer.
    Stats stats;
    SimConfig cfg = make_dramsim3_config(4, "wbsaturation");
    // Tighten the write region to one line so saturation is reachable from a
    // small number of stores even though DDR3 is fast.
    cfg.write_buffer_depth = 1;
    cfg.dramsim3_request_fifo_depth =
        (cfg.num_mshrs + cfg.copy_engine_max_inflight + cfg.write_buffer_depth) *
        (cfg.cache_line_size_bytes / cfg.dramsim3_bytes_per_burst);
    cfg.validate();

    constexpr uint32_t kNumWarps = 4;
    MemFixture f(cfg, stats);
    auto& mem = f.mem;
    LoadGatherBufferFile gather_file(kNumWarps, stats);
    L1Cache cache(/*cache_size=*/4096, cfg.cache_line_size_bytes,
                  cfg.num_mshrs, cfg.write_buffer_depth,
                  mem, gather_file, stats);

    auto pump_one_cycle = [&]() {
        // cache.evaluate() calls handle_responses internally; do NOT
        // double-call it (would double-stage pops on the cross-stage RegFifos
        // and double-decrement outstanding_writes_total_).
        // The gather file evaluates ahead of the cache, as in the production
        // sweep: its round-robin pick runs there, so a completed buffer never
        // reaches the arbiter without it.
        gather_file.evaluate();
        cache.evaluate();              // clears prior-cycle stall flag; drains memory responses
        // Drive both DRAMSim3 halves in sweep order.
        mem.evaluate_fabric();
        mem.evaluate_dram();
        cache.drain_write_buffer();    // submits one entry if mem accepts
        cache.commit();
        // Flip mem_if's REGISTERED next_*_request_ slots into current_*_ so
        // the next cycle's mem.evaluate() can drain them, and commit the
        // backend's enrolled Reg state and the TimingModel-owned cross-stage
        // RegFifos.
        mem.commit();
        f.commit_cross_stage();
        gather_file.commit();
    };

    // Pre-install a line so subsequent stores hit the write buffer (the
    // path that exercises WRITE_BUFFER_FULL — store misses go through MSHRs
    // which would hit MSHR_FULL first under this config).
    constexpr uint32_t kHitLine = 0x100;
    constexpr uint32_t kHitAddr = kHitLine * 128;
    std::array<uint32_t, WARP_SIZE> dummy_results{};
    gather_file.claim(/*warp_id=*/0, /*entry=*/0, /*dest_reg=*/1, 0, 0, 0);
    // Apply REGISTERED claim before cache request.
    gather_file.commit();
    gather_file.evaluate();
    REQUIRE(cache.process_load(kHitAddr, 0, 0xFFFFFFFFu, dummy_results,
                               /*issue_cycle=*/1, 0, 0));
    cache.commit();
    gather_file.commit();
    // Pump until the line is filled. Bound the wait so an unrelated
    // regression doesn't deadlock this test.
    for (uint32_t i = 0; i < 1000 && !gather_file.current_has_result(); ++i) {
        pump_one_cycle();
    }
    REQUIRE(gather_file.current_has_result());
    (void)gather_file.consume_result();
    cache.commit();
    gather_file.commit();

    // Drive store hits at peak rate. With write_buffer_depth=1 and DRAMSim3
    // ingesting at one chunk per DRAM tick (~2.67 chunks/fabric cycle), each
    // submit_write needs chunks_per_line=4 free FIFO slots in the write
    // region — exactly what a wb_depth=1 region holds, so successive submits
    // are gated on completion. Saturation is reachable in a handful of cycles.
    constexpr uint32_t kStoresToIssue = 64;
    constexpr uint32_t kCycleCap = 100000;
    uint32_t stores_accepted = 0;
    uint32_t stores_rejected_by_cache = 0;
    uint64_t observed_wb_full_cycles = 0;

    for (uint32_t cycle = 0; cycle < kCycleCap && stores_accepted < kStoresToIssue; ++cycle) {
        cache.evaluate();
        // cache.evaluate() already calls handle_responses internally. With
        // the cross-stage RegFifo<MemoryResponse> stage_*_pop semantics, a
        // second explicit handle_responses() in the same cycle would stage a
        // second pop on the same front entry AND double-decrement
        // outstanding_writes_total_. Do not duplicate the call.

        // Try one store hit per cycle (cache hits since kHitLine is resident).
        // Cache observable stall state is REGISTERED, so record whether the
        // attempt was rejected this cycle and observe is_stalled /
        // stall_reason after the end-of-cycle commit below.
        bool rejected_this_cycle = false;
        if (stores_accepted < kStoresToIssue) {
            const bool ok = cache.process_store(kHitLine, /*warp_id=*/0,
                                                /*issue_cycle=*/cycle, 0, 0);
            if (ok) {
                ++stores_accepted;
            } else if (cache.next_stall_reason() == CacheStallReason::WRITE_BUFFER_FULL) {
                // A refusal is either write-buffer backpressure or the
                // one-command-in-flight hold on the client face (§5.3); only
                // the former is what this chain is measuring.
                ++stores_rejected_by_cache;
                rejected_this_cycle = true;
            }
        }

        // Stage split.
        mem.evaluate_fabric();
        mem.evaluate_dram();
        cache.drain_write_buffer();
        cache.commit();
        // Flip the staged write request into mem's current_write_request_
        // for next cycle's evaluate to drain.
        mem.commit();
        // Commit cross-stage RegFifos (request_fifo, responses, write_acks)
        // — the dedicated ungated pass in production.
        f.commit_cross_stage();
        gather_file.commit();

        if (rejected_this_cycle) {
            CHECK(cache.next_stalled());
            CHECK(cache.next_stall_reason() == CacheStallReason::WRITE_BUFFER_FULL);
        }
        if (cache.next_stall_reason() == CacheStallReason::WRITE_BUFFER_FULL) {
            ++observed_wb_full_cycles;
        }
    }

    // Drain remaining writes to confirm nothing was lost.
    for (uint32_t i = 0; i < kCycleCap && (!mem.is_idle() || !cache.is_idle() ||
                                            cache.write_buffer_size() > 0); ++i) {
        pump_one_cycle();
    }

    // The whole point of the chain: the cache observed WRITE_BUFFER_FULL at
    // least once, the stall counter incremented, and process_store rejected
    // at least one store while the write buffer was full.
    CHECK(stores_accepted == kStoresToIssue);
    CHECK(stores_rejected_by_cache > 0u);
    CHECK(stats.write_buffer_stall_cycles > 0u);
    CHECK(stats.write_buffer_stall_cycles >= stores_rejected_by_cache);
    CHECK(observed_wb_full_cycles > 0u);

    // External writes match accepted stores — none were silently dropped
    // by the (now bool-respecting) drain_write_buffer.
    CHECK(stats.external_memory_writes == kStoresToIssue);

    // After full drain, the system is idle: no leaks anywhere in the chain.
    CHECK(mem.is_idle());
    CHECK(cache.write_buffer_size() == 0u);
}

TEST_CASE("DRAMSim3Memory: same-line writes each get their own write ack",
          "[dramsim3_memory]") {
    // Regression for the write-ack folding deadlock. DRAMSim3 folds multiple
    // in-flight same-line writes into one write_assembly_ slot and emits one
    // (posted, submit+1) callback; its chunk-address callback is also
    // collapsed by an address-keyed map. If the wrapper derived write acks
    // from that callback, N same-line write-throughs would yield far fewer
    // than N acks -> the cache's per-write-through outstanding-write counter
    // would stick -> the set would stay write-ack-pinned forever -> hang.
    // DRAMSim3Memory instead synthesizes one ack per submit_write.
    Stats stats;
    SimConfig cfg = make_dramsim3_config(4, "samelinewrites");
    MemFixture f(cfg, stats);
    auto& mem = f.mem;

    constexpr uint32_t kLine = 0x20;
    constexpr uint32_t kWrites = 4;  // <= write_buffer_depth, all to ONE line

    for (uint32_t i = 0; i < kWrites; ++i) {
        REQUIRE(mem.submit_write(kLine));
    }
    // Commit so the per-submit pending_write_acks_ entries and the staged
    // request_fifo_ chunk pushes land in current_.
    f.mem.commit();
    f.commit_cross_stage();
    CHECK_FALSE(mem.is_idle());

    // Every write-through must surface its own ack — 1:1, no folding.
    uint32_t acks = 0;
    for (uint32_t c = 0; c < 5000 && acks < kWrites; ++c) {
        f.tick();
        while (mem.current_has_write_ack()) {
            const auto ack = pop_write_ack(f);
            f.commit_cross_stage();
            CHECK(ack.is_write);
            CHECK(ack.line_addr == kLine);
            ++acks;
        }
    }
    CHECK(acks == kWrites);   // would be < kWrites if same-line writes folded
    CHECK(mem.is_idle());

    // The synthetic ack is durability-latent, not posted at submit time:
    // it must not arrive in the first couple of cycles after submit.
    MemFixture f2(cfg, stats);
    auto& mem2 = f2.mem;
    REQUIRE(mem2.submit_write(kLine));
    f2.tick();
    f2.tick();
    CHECK_FALSE(mem2.current_has_write_ack());  // not yet — commit latency pending
}

TEST_CASE("DRAMSim3Memory: write acks anchor to the final accepted beat, not "
          "to submit (backlog regression)",
          "[dramsim3_memory]") {
    // Spec sec 5.6.1: Avalon posts writes, so a write is complete from the
    // SM's point of view once its burst's FINAL BEAT has been accepted -- and
    // the design synthesizes no durability signal on top of that. The ack
    // therefore releases when the line's last chunk is accepted, not when its
    // chunks entered the request FIFO. If it released on submit, a FIFO
    // backlog would report every write complete while its chunks were still
    // queued, and the same-address read hold would let a read past a write
    // that had not reached memory.
    //
    // Construct the backlog deterministically by making the DRAM clock 4x
    // SLOWER than the fabric clock (ticks_per_fabric = 0.25 -> at most one
    // chunk issues every 4 fabric cycles) and submitting 6 lines' worth of
    // chunks (24) up front. The 24th chunk cannot be accepted before 24 DRAM
    // ticks, i.e. 4 * 24 = 96 fabric cycles, so the last ack cannot land
    // before then; DRAM-side refresh and bank stalls only push it later. A
    // submit-anchored release would fire all 6 acks within a couple of cycles
    // of the submits, far below the bound.
    Stats stats;
    SimConfig cfg = make_dramsim3_config(4, "ackissuance");
    cfg.fpga_clock_mhz = 400.0;
    cfg.dram_clock_mhz = 100.0;   // ticks_per_fabric = 0.25
    cfg.write_buffer_depth = 6;
    cfg.dramsim3_request_fifo_depth =
        (4 + cfg.copy_engine_max_inflight + 6) * 4;
    cfg.validate();
    MemFixture f(cfg, stats);
    auto& mem = f.mem;

    constexpr uint32_t kWrites = 6;
    for (uint32_t i = 0; i < kWrites; ++i) {
        REQUIRE(mem.submit_write(0x100 + i));
    }
    f.mem.commit();
    f.commit_cross_stage();
    REQUIRE(mem.in_flight_count() == kWrites);

    uint32_t acks = 0;
    uint32_t cycles = 0;
    uint64_t last_ack_cycle = 0;
    for (; cycles < 20000 && acks < kWrites; ++cycles) {
        f.tick();
        while (mem.current_has_write_ack()) {
            const auto ack = pop_write_ack(f);
            f.commit_cross_stage();
            CHECK(ack.is_write);
            // Issuance order == submit order, constant latency => acks
            // arrive in submit order.
            CHECK(ack.line_addr == 0x100 + acks);
            ++acks;
            last_ack_cycle = cycles;
        }
    }
    REQUIRE(acks == kWrites);   // still exactly 1:1 with submits

    // Acceptance-anchored lower bound: 24 chunks at <= 1 chunk / 4 fabric
    // cycles puts the last accepted beat at >= 96 fabric cycles. The margin
    // below covers the phase accumulator's rounding only; a submit-anchored
    // release would sit two orders of magnitude under it.
    CHECK(last_ack_cycle >= 88);

    CHECK(mem.in_flight_count() == 0);
    CHECK(mem.is_idle());
}

// ── Fabric-side Avalon port model (spec sec 5.6 / 5.6.1) ────────────────────

namespace {

// A config with an explicit fabric/DRAM clock ratio. The default ratio makes
// the DRAM clock slow enough that the DRAM half issues no ClockTick at all
// for the length of a port test (ticks_per_fabric = 0.001): the request FIFO
// then accumulates every staged chunk in push order and never drains, so the
// outbound port's per-cycle behaviour is directly readable off
// request_fifo.current() — FIFO index == the fabric cycle the beat was
// driven. Tests probing the other direction pass their own ratio (a fast DRAM
// isolates the return channel; a quarter-rate DRAM holds chunks undrained).
SimConfig make_port_config(const char* tag, double fpga_mhz = 1000.0,
                           double dram_mhz = 1.0) {
    SimConfig c = make_dramsim3_config(4, tag);
    c.fpga_clock_mhz = fpga_mhz;
    c.dram_clock_mhz = dram_mhz;
    c.validate();
    return c;
}

// Byte address of chunk `i` of `line_addr` under the default 128 B line /
// 32 B burst geometry.
uint64_t chunk_addr(const SimConfig& cfg, uint32_t line_addr, uint32_t i) {
    return static_cast<uint64_t>(line_addr) * cfg.cache_line_size_bytes +
           static_cast<uint64_t>(i) * cfg.dramsim3_bytes_per_burst;
}

} // namespace

TEST_CASE("DRAMSim3Memory: a write burst drives one writedata beat per fabric cycle",
          "[dramsim3_memory]") {
    // Spec sec 5.6.1: a 128 B line moves as one 4-beat burst on the 256-bit
    // f2h_sdram port — the burst occupies command + writedata for
    // chunks_per_line consecutive cycles, one chunk entering the CDC request
    // FIFO per beat. A backend that staged the whole line's chunks in the
    // submit cycle would model a port four times as wide as the attach.
    Stats stats;
    SimConfig cfg = make_port_config("burstbeats");
    MemFixture f(cfg, stats);
    auto& mem = f.mem;
    const uint32_t beats = mem.chunks_per_line();
    REQUIRE(beats == 4u);

    constexpr uint32_t kLine = 0x30;
    REQUIRE(mem.submit_write(kLine));
    f.mem.commit();
    f.commit_cross_stage();
    // Beat 1 only — not the whole line.
    CHECK(mem.request_fifo_size() == 1u);

    for (uint32_t beat = 2; beat <= beats; ++beat) {
        f.tick();
        CHECK(mem.request_fifo_size() == beat);
    }
    // The burst ends after exactly `beats` beats; the port drives nothing more.
    f.tick();
    f.tick();
    CHECK(mem.request_fifo_size() == beats);

    const auto& q = f.request_fifo.current();
    REQUIRE(q.size() == beats);
    for (uint32_t i = 0; i < beats; ++i) {
        CHECK(q[i].is_write);
        CHECK(q[i].line_addr == kLine);
        CHECK(q[i].chunk_byte_addr == chunk_addr(cfg, kLine, i));
    }
}

TEST_CASE("DRAMSim3Memory: back-to-back writes sustain one line per burst length",
          "[dramsim3_memory]") {
    // Spec sec 5.6.1: writes never reorder and a burst is never interleaved,
    // so a second write's first beat cannot be driven until the first write's
    // burst has released the port — an initiation interval of chunks_per_line
    // fabric cycles per write line.
    Stats stats;
    SimConfig cfg = make_port_config("burstb2b");
    MemFixture f(cfg, stats);
    auto& mem = f.mem;
    const uint32_t beats = mem.chunks_per_line();

    constexpr uint32_t kFirst  = 0x40;
    constexpr uint32_t kSecond = 0x41;
    REQUIRE(mem.submit_write(kFirst));
    REQUIRE(mem.submit_write(kSecond));   // accepted, but queued behind the burst
    f.mem.commit();
    f.commit_cross_stage();
    CHECK(mem.request_fifo_size() == 1u);

    // Cycles 1..beats-1 belong to the first line; the second line's first beat
    // cannot appear before cycle `beats`.
    for (uint32_t c = 1; c < beats; ++c) {
        f.tick();
        REQUIRE(mem.request_fifo_size() == c + 1u);
        CHECK(f.request_fifo.current()[c].line_addr == kFirst);
    }
    f.tick();
    REQUIRE(mem.request_fifo_size() == beats + 1u);
    const auto& q = f.request_fifo.current();
    CHECK(q[beats].line_addr == kSecond);
    CHECK(q[beats].is_write);
    CHECK(q[beats].chunk_byte_addr == chunk_addr(cfg, kSecond, 0));
}

TEST_CASE("DRAMSim3Memory: an uncontended read command posts its whole burst "
          "in one cycle", "[dramsim3_memory]") {
    // Spec sec 5.6.1: a read occupies the port for a single command cycle
    // (burstcount = chunks_per_line); the data returns on the separate
    // read-return channel. The command must therefore not be beat-serialized
    // the way a write burst is, and must add no cycles over a wrapper driving
    // the bus as the command arrives.
    Stats stats;
    SimConfig cfg = make_port_config("readcmd");
    MemFixture f(cfg, stats);
    auto& mem = f.mem;
    const uint32_t beats = mem.chunks_per_line();

    constexpr uint32_t kLine = 0x50;
    constexpr uint32_t kId   = 3;
    REQUIRE(mem.submit_read(kLine, kId));
    f.mem.commit();
    f.commit_cross_stage();
    CHECK(mem.request_fifo_size() == beats);
    CHECK_FALSE(mem.next_request_stall());

    const auto& q = f.request_fifo.current();
    REQUIRE(q.size() == beats);
    for (uint32_t i = 0; i < beats; ++i) {
        CHECK_FALSE(q[i].is_write);
        CHECK(q[i].line_addr == kLine);
        CHECK(q[i].mshr_id == kId);
        CHECK(q[i].chunk_byte_addr == chunk_addr(cfg, kLine, i));
    }

    // The command is done: no further chunks trickle out on later cycles.
    f.tick();
    f.tick();
    CHECK(mem.request_fifo_size() == beats);
}

TEST_CASE("DRAMSim3Memory: a same-cycle read and write never share the outbound port",
          "[dramsim3_memory]") {
    // Spec sec 5.6.1: `read` and `write` are never asserted concurrently, and
    // sec 5.6 gives the read the port unconditionally when both queues have a
    // head. The write is still accepted (the cache's no-retry invariant holds)
    // but its first beat is deferred to a later cycle — a port that admitted
    // both in one cycle would model two independent command ports.
    Stats stats;
    SimConfig cfg = make_port_config("porttie");
    MemFixture f(cfg, stats);
    auto& mem = f.mem;
    const uint32_t beats = mem.chunks_per_line();

    constexpr uint32_t kReadLine  = 0x60;
    constexpr uint32_t kWriteLine = 0x61;
    // Mirrors evaluate_fabric's drain order: the read request slot first.
    REQUIRE(mem.submit_read(kReadLine, 1));
    REQUIRE(mem.submit_write(kWriteLine));
    f.mem.commit();
    f.commit_cross_stage();

    // Only the read's burst was posted this cycle.
    REQUIRE(mem.request_fifo_size() == beats);
    for (uint32_t i = 0; i < beats; ++i) {
        CHECK_FALSE(f.request_fifo.current()[i].is_write);
    }

    // The write's beats follow, one per cycle, strictly behind every read chunk.
    for (uint32_t c = 1; c <= beats; ++c) {
        f.tick();
        REQUIRE(mem.request_fifo_size() == beats + c);
        const auto& e = f.request_fifo.current()[beats + c - 1];
        CHECK(e.is_write);
        CHECK(e.line_addr == kWriteLine);
        CHECK(e.chunk_byte_addr == chunk_addr(cfg, kWriteLine, c - 1));
    }
}

TEST_CASE("DRAMSim3Memory: a read never preempts a write burst but outranks a "
          "queued write", "[dramsim3_memory]") {
    // Two arbitration rules at once (spec sec 5.6 / 5.6.1):
    //   - a burst in progress is never preempted, so a read arriving mid-burst
    //     waits for the burst's remaining beats rather than splitting it;
    //   - once the port frees, a queued read wins over a queued write
    //     unconditionally and without aging.
    // Both contenders are made to arrive on the same cycle so the arbiter is
    // genuinely exercised, not just the single-source path.
    Stats stats;
    SimConfig cfg = make_port_config("readvsburst");
    MemFixture f(cfg, stats);
    auto& mem = f.mem;
    const uint32_t beats = mem.chunks_per_line();

    constexpr uint32_t kBurstLine  = 0x70;   // burst already in progress
    constexpr uint32_t kReadLine   = 0x71;
    constexpr uint32_t kQueuedWrite = 0x72;

    REQUIRE(mem.submit_write(kBurstLine));   // beat 1 posted now
    // Both a read and a write arrive on the next fabric cycle, mid-burst.
    mem.set_next_read_request(kReadLine, 2);
    mem.set_next_write_request(kQueuedWrite);
    f.mem.commit();
    f.commit_cross_stage();
    REQUIRE(mem.request_fifo_size() == 1u);

    // Cycles 1..beats-1: the burst keeps the port; nothing else is interleaved.
    for (uint32_t c = 1; c < beats; ++c) {
        f.tick();
        REQUIRE(mem.request_fifo_size() == c + 1u);
        const auto& e = f.request_fifo.current()[c];
        CHECK(e.is_write);
        CHECK(e.line_addr == kBurstLine);
    }

    // The cycle the burst releases the port, the queued READ takes it — the
    // whole command posts at once.
    f.tick();
    REQUIRE(mem.request_fifo_size() == 2u * beats);
    for (uint32_t i = 0; i < beats; ++i) {
        const auto& e = f.request_fifo.current()[beats + i];
        CHECK_FALSE(e.is_write);
        CHECK(e.line_addr == kReadLine);
    }

    // Only then does the queued write burst start, one beat per cycle.
    for (uint32_t c = 1; c <= beats; ++c) {
        f.tick();
        REQUIRE(mem.request_fifo_size() == 2u * beats + c);
        const auto& e = f.request_fifo.current()[2u * beats + c - 1];
        CHECK(e.is_write);
        CHECK(e.line_addr == kQueuedWrite);
        CHECK(e.chunk_byte_addr == chunk_addr(cfg, kQueuedWrite, c - 1));
    }
    // Nothing was dropped and nothing extra was driven.
    CHECK(mem.request_fifo_size() == 3u * beats);
}

TEST_CASE("DRAMSim3Memory: read fills stream back one line per burst length",
          "[dramsim3_memory]") {
    // Spec sec 5.6.1: a completed line returns over chunks_per_line
    // readdatavalid beats and is presented to the cache on the final beat, so
    // fill delivery is bounded to one line per chunks_per_line fabric cycles
    // regardless of how fast DRAM retires the underlying chunks. The DRAM
    // clock here is 64x the fabric clock, so DRAM retires lines faster than
    // one per fabric cycle — every gap observed below is the return channel's,
    // not DRAM's. A return path that delivered on completion would show gaps
    // of about one cycle.
    Stats stats;
    SimConfig cfg = make_port_config("returnbeats", 50.0, 3200.0);
    MemFixture f(cfg, stats);
    auto& mem = f.mem;
    const uint32_t beats = mem.chunks_per_line();

    constexpr uint32_t N = 4;
    for (uint32_t i = 0; i < N; ++i) {
        REQUIRE(mem.submit_read(0x900 + i, i));
    }
    f.mem.commit();
    f.commit_cross_stage();

    // Responses are left queued so each arrival is visible as a size step.
    std::vector<uint32_t> arrival_cycles;
    std::size_t prev = 0;
    bool one_per_cycle = true;
    bool in_flight_conserved = true;
    bool idle_while_streaming = false;
    for (uint32_t c = 1; c <= 4000 && arrival_cycles.size() < N; ++c) {
        f.tick();
        const std::size_t now = mem.response_count();
        if (now - prev > 1u) one_per_cycle = false;
        if (now > prev) arrival_cycles.push_back(c);
        prev = now;
        // A read past DRAM completion is still in flight until its final beat.
        if (mem.in_flight_count() + mem.response_count() != N) {
            in_flight_conserved = false;
        }
        if (arrival_cycles.size() < N && mem.is_idle()) idle_while_streaming = true;
    }
    REQUIRE(arrival_cycles.size() == N);
    CHECK(one_per_cycle);
    CHECK(in_flight_conserved);
    CHECK_FALSE(idle_while_streaming);

    for (std::size_t i = 1; i < arrival_cycles.size(); ++i) {
        INFO("arrival " << i << " at cycle " << arrival_cycles[i]
             << ", previous at " << arrival_cycles[i - 1]);
        CHECK(arrival_cycles[i] - arrival_cycles[i - 1] >= beats);
    }
    CHECK(arrival_cycles.back() - arrival_cycles.front() >= (N - 1) * beats);

    // Drain and confirm nothing leaked through the return channel.
    while (mem.next_has_response()) {
        (void)pop_response(f);
        f.commit_cross_stage();
    }
    CHECK(mem.in_flight_count() == 0u);
    CHECK(mem.is_idle());
}

TEST_CASE("DRAMSim3Memory: the write-region bound covers queued and in-burst chunks",
          "[dramsim3_memory]") {
    // The write region is write_buffer_depth lines deep (spec sec 5.6). A
    // bound that counted only chunks already resident in the request FIFO
    // would accept far more lines than the region holds, since a queued
    // command and an in-progress burst have most of their chunks still
    // outside the FIFO. Here the DRAM clock is a quarter of the fabric clock,
    // so nothing has drained when the third line is offered.
    Stats stats;
    SimConfig cfg = make_port_config("writeregionqueued", 400.0, 100.0);
    cfg.write_buffer_depth = 2;
    cfg.dramsim3_request_fifo_depth =
        (cfg.num_mshrs + cfg.copy_engine_max_inflight + cfg.write_buffer_depth) *
        (cfg.cache_line_size_bytes / cfg.dramsim3_bytes_per_burst);
    cfg.validate();
    MemFixture f(cfg, stats);
    auto& mem = f.mem;

    constexpr uint32_t kA = 0x80;
    constexpr uint32_t kB = 0x81;
    constexpr uint32_t kC = 0x82;
    REQUIRE(mem.submit_write(kA));        // burst starts
    REQUIRE(mem.submit_write(kB));        // queued behind it
    CHECK_FALSE(mem.submit_write(kC));    // region full: only one beat is in the FIFO
    f.mem.commit();
    f.commit_cross_stage();
    CHECK(mem.request_fifo_size() == 1u);
    CHECK(stats.external_memory_writes == 2u);

    // The backward stall reports the same saturation to the cache.
    f.mem.evaluate_fabric();
    CHECK(mem.next_request_stall());
    f.mem.evaluate_dram();
    f.mem.commit();
    f.commit_cross_stage();

    // Acceptance resumes once the DRAM half has drained a line's worth of
    // chunks out of the region.
    uint32_t accept_cycle = 0;
    for (uint32_t c = 1; c <= 20000; ++c) {
        f.tick();
        if (mem.submit_write(kC)) {
            accept_cycle = c;
            break;
        }
    }
    CHECK(accept_cycle > 0u);
    CHECK(stats.external_memory_writes == 3u);
    f.mem.commit();
    f.commit_cross_stage();

    // All three lines retire, one ack each, and the port drains fully.
    uint32_t acks = 0;
    for (uint32_t c = 0; c < 20000 && acks < 3u; ++c) {
        f.tick();
        while (mem.current_has_write_ack()) {
            const auto ack = pop_write_ack(f);
            f.commit_cross_stage();
            CHECK(ack.is_write);
            ++acks;
        }
    }
    CHECK(acks == 3u);
    CHECK(mem.request_fifo_size() == 0u);
    CHECK(mem.in_flight_count() == 0u);
    CHECK(mem.is_idle());
}

TEST_CASE("DRAMSim3Memory: idle stays false while the outbound port has work "
          "queued", "[dramsim3_memory]") {
    // A command accepted into pending_read_cmds_ / pending_write_cmds_, or a
    // burst part-way through its beats, is work the backend still owes. An
    // is_idle() that inspected only the request FIFO and the completion queues
    // would report quiescence with commands still queued, and a launch-teardown
    // check gated on it would tear down mid-transfer.
    Stats stats;
    SimConfig cfg = make_port_config("portidle");
    MemFixture f(cfg, stats);
    auto& mem = f.mem;
    const uint32_t beats = mem.chunks_per_line();

    REQUIRE(mem.submit_write(0x90));   // burst in progress
    mem.set_next_read_request(0x91, 0);
    f.mem.commit();
    f.commit_cross_stage();
    CHECK_FALSE(mem.is_idle());

    for (uint32_t c = 0; c < 3u * beats; ++c) {
        f.tick();
        CHECK_FALSE(mem.is_idle());
    }
    // The read is in flight and the write is unacked: both are counted.
    CHECK(mem.in_flight_count() >= 2u);
}

// ---------------------------------------------------------------------------
// Same-address port ordering (spec sec 5.6.1, backend item 5).
//
// The f2h_sdram port executes overlapping-address transactions in the order it
// receives them, and sec 5.4's store->load closure rests on that sentence.
// DRAMSim3 is a DRAM controller with its own queue policy and will reorder an
// overlapping read past a queued write, so the backend models the port
// contract explicitly: a read command is held at the outbound port while any
// write to its line is still outstanding -- submitted and not yet retired by
// its write completion.
// ---------------------------------------------------------------------------

// Runs one read of `read_line` behind one write of `write_line`, and reports
// how long the read took to complete plus how many cycles it spent held.
namespace {

struct ReadBehindWrite {
    uint32_t cycles_to_response = 0;
    uint64_t hold_cycles = 0;
    uint64_t cycles_to_write_ack = 0;
};

ReadBehindWrite read_behind_write(const char* tag, uint32_t write_line,
                                  uint32_t read_line) {
    ReadBehindWrite result;
    Stats stats;
    SimConfig cfg = make_dramsim3_config(4, tag);
    MemFixture f(cfg, stats);
    auto& mem = f.mem;

    // The write goes first; the read of a possibly-overlapping line follows
    // one cycle later, while the write is still outstanding in the backend.
    REQUIRE(mem.submit_write(write_line));
    f.mem.commit();
    f.commit_cross_stage();
    mem.set_next_read_request(read_line, 0);
    f.mem.commit();
    f.commit_cross_stage();

    uint32_t cycles = 0;
    while (!mem.current_has_response() && cycles < MAX_EVALUATES) {
        f.tick();
        ++cycles;
        if (result.cycles_to_write_ack == 0 && mem.current_has_write_ack()) {
            result.cycles_to_write_ack = cycles;
        }
    }
    REQUIRE(mem.current_has_response());
    REQUIRE(mem.current_response_front().line_addr == read_line);
    result.cycles_to_response = cycles;
    result.hold_cycles = stats.external_read_order_hold_cycles;
    return result;
}

}  // namespace

TEST_CASE("DRAMSim3Memory: a read never overtakes an outstanding write to its line",
          "[dramsim3_memory]") {
    // Same line: the read may not be presented to the DRAM model until the
    // write's completion has retired it from the backend's outstanding set, so
    // the read lands strictly after the write ack. A read of a DIFFERENT line
    // is the control -- it is not held at all, and completes sooner.
    constexpr uint32_t kLine = 0x40;
    constexpr uint32_t kOtherLine = 0x41;

    const ReadBehindWrite overlapping =
        read_behind_write("readorderhold", kLine, kLine);
    const ReadBehindWrite disjoint =
        read_behind_write("readorderfree", kLine, kOtherLine);

    // The overlapping read was held, and only the overlapping one.
    REQUIRE(overlapping.hold_cycles > 0);
    REQUIRE(disjoint.hold_cycles == 0);
    // It was held until the write completed -- its final beat accepted -- and
    // only then presented to the DRAM model.
    REQUIRE(overlapping.cycles_to_write_ack > 0);
    REQUIRE(overlapping.cycles_to_response > overlapping.cycles_to_write_ack);
    // Total latency is NOT a cross-arm proxy for the hold: the overlapping
    // read addresses the row the write just opened and collects the row-buffer
    // hit the disjoint control cannot, so it can finish sooner despite being
    // held. The ordering property is the per-arm one above plus the hold
    // counters -- a read released early would show hold_cycles == 0 and a
    // response ahead of its own write's completion.
}

TEST_CASE("DRAMSim3Memory: a held read yields the port to the write it waits on",
          "[dramsim3_memory]") {
    // The no-deadlock half of the same-address hold (spec sec 5.6.1): a held
    // read must not keep the port, or a saturated write region plus a
    // same-line pending read would starve both queues permanently -- the
    // writes cannot drain because the read holds the port, and the read cannot
    // issue because the writes have not retired.
    //
    // Every write here targets the line the read wants, so the hold is
    // asserted continuously from the moment the read is queued until the last
    // write retires. If the held read kept the port, nothing would ever
    // complete and the pump below would run out its cap.
    Stats stats;
    SimConfig cfg = make_dramsim3_config(4, "readorderyield");
    MemFixture f(cfg, stats);
    auto& mem = f.mem;
    constexpr uint32_t kLine = 0x50;
    const uint32_t writes = cfg.write_buffer_depth;

    // Saturate the write region with same-line writes, one per cycle.
    for (uint32_t i = 0; i < writes; ++i) {
        REQUIRE(mem.submit_write(kLine));
        f.mem.commit();
        f.commit_cross_stage();
    }
    // The read arrives with every one of them outstanding.
    mem.set_next_read_request(kLine, 0);
    f.mem.commit();
    f.commit_cross_stage();

    uint32_t acks = 0;
    uint32_t cycles = 0;
    while ((acks < writes || !mem.current_has_response()) &&
           cycles < MAX_EVALUATES) {
        f.tick();
        ++cycles;
        while (mem.current_has_write_ack()) {
            REQUIRE(pop_write_ack(f).line_addr == kLine);
            ++acks;
            f.commit_cross_stage();
        }
    }
    // Both queues drained: the writes made progress under the hold, and the
    // read issued once they had.
    REQUIRE(acks == writes);
    REQUIRE(mem.current_has_response());
    REQUIRE(mem.current_response_front().line_addr == kLine);
    REQUIRE(stats.external_read_order_hold_cycles > 0);

    (void)pop_response(f);
    f.commit_cross_stage();
    for (uint32_t i = 0; i < 4u * cfg.cache_line_size_bytes && !mem.is_idle(); ++i) {
        f.tick();
    }
    REQUIRE(mem.is_idle());
}
