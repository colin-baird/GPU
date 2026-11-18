// Pure-unit tests for the asynchronous global->SMEM COPY ENGINE
// (gpu_architectural_spec.md sec 4.6.2).
//
// The engine is a purely TIMING-model construct: the functional model
// performs the whole copy at issue (spec sec 2.7.2), so nothing here can
// change a numeric result. What it models is *when* the bytes would land:
//
//   * A row walker over the head descriptor. Row r's source extent is
//     [G + r*S, G + r*S + L); the walker issues the covering aligned line
//     reads, ceil((offset_in_line + L) / cache_line_size_bytes) of them.
//   * Reads are pipelined ACROSS rows, bounded by copy_engine_max_inflight
//     RESIDENT line buffers -- one per issued line, held from the read's
//     issue until the row it covers has been WRITTEN, not until its response
//     returns.
//   * A row becomes writable when ALL its covering lines have responded;
//     rows are written IN ORDER, one conflict-free bank-row group per
//     port-owned cycle (ceil(L / (4 * shared_mem_banks)) groups per row).
//   * Getting a row TO that first group costs three cycles: readiness is a
//     registered predicate over the row window, so it stands the cycle AFTER
//     the response pop that completed the row, and the row formatter then
//     primes for two cycles (the grant's own acquire cycle hides inside the
//     priming). Every row pays it -- back-to-back ready rows inside one grant
//     window included, where it reads as a two-cycle bubble between the last
//     group of one row and the first of the next.
//   * A descriptor completes when its LAST scratchpad write commits -- not
//     when its last line returns. That is what makes CPWAIT a visibility
//     gate rather than a memory-latency gate.
//   * Completions are strictly serialized through the FIFO head, at most one
//     per cycle, in arrival order (the spec sec 4.6.2 RTL obligation that
//     CPWAIT imm > 0 depends on).
//   * The unit is a canonical FROZEN unit: on a frozen cycle no row advances
//     and no completion fires.
//
// Driven at the unit level (CopyEngine + a FixedLatencyMemory, with no
// SharedMemoryUnit wired, so the write-port grant always sees the ports
// free) -- every cycle number below is therefore derivable in closed form.
// The one exception is the line-buffer RESIDENCY case, which needs the write
// port to be genuinely unavailable to separate residency from outstanding
// reads; it runs on its own DeniedPortFixture (CopyEngine +
// SharedMemoryUnit). The arbitration and end-to-end counterparts live in
// test_copy_write_arbitration.cpp / test_copy_backpressure_wait.cpp /
// test_copy_memory_path.cpp.

#include "catch.hpp"
#include "gpu_sim/isa.h"
#include "gpu_sim/stats.h"
#include "gpu_sim/timing/copy_engine.h"
#include "gpu_sim/timing/ldst_unit.h"
#include "gpu_sim/timing/memory_interface.h"
#include "gpu_sim/timing/scoreboard.h"
#include "gpu_sim/timing/shared_memory_unit.h"
#include "gpu_sim/timing/writeback_arbiter.h"
#include "queued_writeback_source.h"

#include <algorithm>
#include <cstdint>
#include <sstream>
#include <string>
#include <vector>

using namespace gpu_sim;

namespace {

constexpr uint32_t kLine = 128;        // cache_line_size_bytes
constexpr uint32_t kBanks = 32;        // shared_mem_banks
constexpr uint32_t kNumMshrs = 4;      // response-id range base (spec sec 5.3.4)
constexpr uint32_t kLatency = 4;       // external_memory_latency_cycles
constexpr uint32_t kInflight = 4;      // copy_engine_max_inflight
constexpr uint32_t kFifoDepth = 8;     // copy_fifo_depth
constexpr uint32_t kBramLatency = 1;   // scratchpad BRAM latency (spec sec 5.7)

// One conflict-free bank-row write covers 4 bytes per bank (spec sec 4.6.2).
constexpr uint32_t kWriteGroupBytes = kBanks * 4;  // 128

// Derived cycle constants, spelled out rather than hard-coded. With the
// fixture's tick order {mem.evaluate_fabric -> engine.evaluate} and one
// logical cycle per tick (the first tick is cycle 1):
//   cycle 1              accept() stages the FIFO push; it commits at end of 1.
//   cycle 2              the descriptor is visible at the committed FIFO
//                        front; the walker pushes row 0 and STAGES the first
//                        line read into the shared request slot.
//   cycle 3              mem.evaluate_fabric drains the committed request
//                        into in_flight_ with cycles_remaining = kLatency and
//                        immediately decrements it.
//   cycle 2 + kLatency   cycles_remaining hits 0 -> the response is staged and
//                        committed at end of that cycle.
//   cycle 3 + kLatency   the engine pops the response; row 0's last line has
//                        landed, so the REGISTERED readiness predicate is
//                        evaluated true at the end of this cycle.
//   cycle 4 + kLatency   readiness stands: the formatter loads row 0 and the
//                        engine REQUESTS the write-port grant (a REGISTERED
//                        Reg<bool>: one cycle to acquire, which the priming
//                        below covers).
//   cycle 5 + kLatency   the formatter's second priming cycle; the grant is
//                        committed from here on.
//   cycle 6 + kLatency   the row's first (here only) write group is
//                        presented -> the descriptor completes.
constexpr uint64_t kFirstIssueCycle = 2;
constexpr uint64_t kFirstResponseCycle = kFirstIssueCycle + kLatency + 1;
// Response pop -> +1 registered readiness -> +2 formatter priming.
constexpr uint64_t kRowAcquireCycles = 3;
constexpr uint64_t kOneRowOneGroupCompletion =
    kFirstResponseCycle + kRowAcquireCycles;

// One CopyEngine driven directly against a FixedLatencyMemory, plus an
// optional writeback-stall source pair. One logical cycle per tick().
struct CopyFixture {
    Stats stats;
    RegFifo<MemoryResponse> responses;
    RegFifo<MemoryResponse> write_acks;
    FixedLatencyMemory mem;
    Scoreboard scoreboard;
    WritebackArbiter arbiter;
    // Two dummy sources whose simultaneous results make the arbiter raise the
    // writeback-stall equation (a load preempting a due fixed writeback, spec
    // sec 4.7) -- the only way to exercise the engine's freeze without a whole
    // TimingModel. The stall is REGISTERED, so the freeze lands on the cycle
    // AFTER the one the collision is raised on.
    QueuedWritebackSource ldst_src{ExecUnit::LDST};
    QueuedWritebackSource alu_src{ExecUnit::ALU};
    CopyEngine engine;
    uint64_t cycle = 0;

    explicit CopyFixture(uint32_t inflight = kInflight,
                         uint32_t fifo_depth = kFifoDepth,
                         uint32_t latency = kLatency)
        : mem(latency, stats),
          arbiter(scoreboard, stats),
          engine(fifo_depth, inflight, kNumMshrs, kLine, kBanks, stats) {
        mem.set_response_queues(&responses, &write_acks);
        arbiter.add_source(&ldst_src);
        arbiter.add_source(&alu_src);
        engine.set_memory_interface(&mem);
        engine.set_scoreboard(&scoreboard);
        engine.set_writeback_arbiter(&arbiter);
    }

    static DispatchInput make_desc(uint32_t warp, uint32_t src_base,
                                   uint32_t dest_base, uint32_t stride,
                                   uint32_t rows, uint32_t row_bytes,
                                   uint32_t mode = isa::COPY_MODE_LINEAR) {
        DispatchInput input;
        input.decoded.type = InstructionType::COPY_ASYNC;
        input.decoded.target_unit = ExecUnit::COPY;
        input.warp_id = warp;
        input.trace.copy_src_base = src_base;
        input.trace.copy_dest_base = dest_base;
        input.trace.copy_row_stride = stride;
        input.trace.copy_shape_packed =
            (mode << isa::COPY_SHAPE_MODE_SHIFT) |
            (rows << isa::COPY_SHAPE_ROWS_SHIFT) |
            (row_bytes << isa::COPY_SHAPE_ROW_BYTES_SHIFT);
        return input;
    }

    // Enqueue a descriptor the way the scheduler does: the outstanding-copy
    // counter is incremented at ISSUE, the engine's accept() lands a cycle
    // later. The fixture folds both into one tick, which is enough for the
    // ordering claims below (they only care about the DECREMENT order).
    // `collide` raises the arbitration event on THIS cycle; the freeze it
    // registers is felt on the NEXT tick.
    void tick(const DispatchInput* accept_input = nullptr,
              bool collide = false) {
        engine.seed_next();
        scoreboard.seed_next();
        if (collide) {
            WritebackEntry e;
            e.valid = true;
            ldst_src.enqueue(e);
            alu_src.enqueue(e);
        }
        arbiter.evaluate();
        mem.evaluate_fabric();
        if (accept_input != nullptr) {
            scoreboard.increment_outstanding_copy(accept_input->warp_id);
            engine.accept(*accept_input, cycle);
        }
        engine.evaluate();
        engine.commit();
        arbiter.commit();
        scoreboard.commit();
        mem.commit();
        // The ungated cross-stage FIFO commit pass.
        responses.commit();
        write_acks.commit();
        ++cycle;
    }

    // Runs until `n` descriptors have completed (or `limit` cycles pass),
    // returning the logical cycle of each completion.
    std::vector<uint64_t> run_until_completions(
        const std::vector<DispatchInput>& descs, size_t n,
        uint64_t limit = 4000) {
        std::vector<uint64_t> completions;
        uint64_t seen = 0;
        for (uint64_t i = 0; i < limit && completions.size() < n; ++i) {
            if (i < descs.size()) {
                tick(&descs[i]);
            } else {
                tick();
            }
            if (stats.copy_descriptors_completed > seen) {
                completions.push_back(cycle);
                seen = stats.copy_descriptors_completed;
            }
        }
        return completions;
    }
};

// A SIMT store whose 32 lanes address `degree` distinct words on ONE bank:
// under the fixed bank mapping that is not butterfly-routable, so the drain
// costs kBramLatency + degree cycles of write-port ownership (spec sec 5.7).
// At degree 32 that is a 33-cycle window in which the copy engine cannot be
// granted the write ports.
AddrGenFIFOEntry make_conflicting_store(uint32_t warp_id, uint32_t degree) {
    AddrGenFIFOEntry e;
    e.valid = true;
    e.warp_id = warp_id;
    e.dest_reg = 0;
    e.issue_cycle = 0;
    e.trace.warp_id = warp_id;
    e.trace.pc = 0x100;
    e.trace.is_shared_store = true;
    e.trace.active_mask = 0xFFFFFFFFu;
    e.trace.decoded.rd = 0;
    e.trace.decoded.has_rd = false;
    for (uint32_t i = 0; i < WARP_SIZE; ++i) {
        e.trace.mem_addresses[i] =
            static_cast<uint32_t>((i % degree) * kBanks * 4u);
        e.trace.results[i] = 0xA000 + i;
        e.trace.mem_size[i] = 4;
    }
    return e;
}

// CopyEngine + SharedMemoryUnit over a local cross-stage scratchpad RegFifo,
// ticked in the production sweep order (copy_engine -> shared_mem_unit, the
// backward write-port acquire wire's producer before its consumer). The only
// thing this fixture adds over CopyFixture is a real occupant for the
// scratchpad write ports; no writeback arbiter is wired, so the engine never
// freezes and every cycle below is the engine's own.
struct DeniedPortFixture {
    Stats stats;
    RegFifo<MemoryResponse> responses;
    RegFifo<MemoryResponse> write_acks;
    RegFifo<AddrGenFIFOEntry> smem_fifo;
    FixedLatencyMemory mem;
    SharedMemoryUnit smem;
    CopyEngine engine;
    uint64_t cycle = 0;

    DeniedPortFixture()
        : mem(kLatency, stats),
          smem(kBanks, kBramLatency, stats),
          engine(kFifoDepth, kInflight, kNumMshrs, kLine, kBanks, stats) {
        mem.set_response_queues(&responses, &write_acks);
        smem.set_shared_mem_fifo(&smem_fifo);
        smem.set_copy_engine(&engine);
        engine.set_memory_interface(&mem);
        engine.set_shared_memory_unit(&smem);
    }

    void push_smem(const AddrGenFIFOEntry& e) { smem_fifo.stage_push(e); }

    void tick(const DispatchInput* accept_input = nullptr) {
        engine.seed_next();
        smem.seed_next();
        mem.evaluate_fabric();
        if (accept_input != nullptr) engine.accept(*accept_input, cycle);
        engine.evaluate();
        smem.evaluate();
        engine.commit();
        smem.commit();
        mem.commit();
        // The ungated cross-stage FIFO commit pass.
        smem_fifo.commit();
        responses.commit();
        write_acks.commit();
        ++cycle;
    }
};

}  // namespace

// ---------------------------------------------------------------------------
// Claim: a one-row, one-line, one-write-group descriptor completes exactly
// kLatency + 6 cycles after accept, and completion means "the scratchpad
// write committed", not "the line returned" (spec sec 4.6.2 Completion).
//
// The falsifier is the gap between the response and the completion: a model
// that retired the descriptor when its last DRAM response arrived would
// complete at kFirstResponseCycle, three cycles early -- and CPWAIT would then
// release before the data was in the scratchpad. The gap's own three cycles
// are the acquire path of spec sec 4.6.2's write cadence (registered
// readiness, then two priming cycles).
// ---------------------------------------------------------------------------
TEST_CASE("CopyEngine: a single-row descriptor completes on its row write, "
          "three cycles after its line returns",
          "[copy][engine]") {
    CopyFixture f;
    const DispatchInput d =
        CopyFixture::make_desc(0, 0x1000, 0x0000, kLine, 1, kLine);
    const auto completions = f.run_until_completions({d}, 1);
    REQUIRE(completions.size() == 1);
    CHECK(completions[0] == kOneRowOneGroupCompletion);
    CHECK(kOneRowOneGroupCompletion == kLatency + 6);

    CHECK(f.stats.copy_line_reads == 1);
    CHECK(f.stats.copy_rows_written == 1);
    CHECK(f.stats.copy_descriptors_completed == 1);
    // The counter decrement rode the backward completion wire.
    CHECK(f.scoreboard.current_outstanding_copy(0) == 0);
    // The engine is genuinely drained: FIFO empty and no line in flight.
    CHECK_FALSE(f.engine.current_busy());
    CHECK(f.engine.current_inflight_lines() == 0);
    CHECK(f.engine.current_pending_rows() == 0);
    // The grant is released the cycle after the last row is written (a
    // REGISTERED Reg<bool>: one cycle to acquire, one to release).
    CHECK(f.engine.current_smem_write_owned());
    f.tick();
    CHECK_FALSE(f.engine.current_smem_write_owned());
}

// ---------------------------------------------------------------------------
// Claim: the row walker issues exactly ceil((offset_in_line + L) / line) lines
// per row (spec sec 4.6.2), so an UNALIGNED source base costs an extra read
// and a 256-B extent straddling a line boundary costs three.
//
// A model that computed ceil(L / line) instead -- ignoring the intra-line
// offset -- would report 1 / 2 / 2 for the three unaligned cases below.
// ---------------------------------------------------------------------------
TEST_CASE("CopyEngine: covering-line count follows the intra-line offset",
          "[copy][engine]") {
    struct Case {
        uint32_t src_base;
        uint32_t row_bytes;
        uint32_t rows;
        uint64_t expected_lines;
        const char* label;
    };
    const Case cases[] = {
        {0x1000, 128, 1, 1, "aligned, exactly one line"},
        {0x1000, 256, 1, 2, "aligned, two lines"},
        {0x1040, 128, 1, 2, "offset 64, one line's worth -> straddles two"},
        {0x1040, 256, 1, 3, "offset 64, 256 B extent -> straddles three"},
        {0x1000, 4, 1, 1, "minimum legal row, one line"},
        {0x1000, 128, 4, 4, "four aligned rows, one line each"},
    };
    for (const Case& c : cases) {
        CAPTURE(c.label);
        CopyFixture f;
        // Stride == row_bytes keeps every row's offset equal to the base's,
        // so the per-row count is uniform and the total is exact.
        const DispatchInput d = CopyFixture::make_desc(
            0, c.src_base, 0x0000, c.row_bytes, c.rows, c.row_bytes);
        const auto completions = f.run_until_completions({d}, 1);
        REQUIRE(completions.size() == 1);
        CHECK(f.stats.copy_line_reads == c.expected_lines);
        CHECK(f.stats.copy_rows_written == c.rows);
    }
}

// ---------------------------------------------------------------------------
// Claim: a row is written as ceil(L / (4 * shared_mem_banks)) conflict-free
// bank-row groups, one per port-owned cycle (spec sec 4.6.2). A 128-B row is
// one cycle; a 256-B row is two; a 512-B row is four.
//
// Observed through copy_rows_written (one per row, regardless of group count)
// plus the completion cycle, which grows by exactly one per extra group.
// ---------------------------------------------------------------------------
TEST_CASE("CopyEngine: a row costs one port-owned cycle per bank-row group",
          "[copy][engine]") {
    // A single row whose lines all return before the first write can start,
    // so the completion cycle isolates the write-group count. With L bytes
    // the row needs ceil(L/128) line reads issued one per cycle from cycle 2,
    // the last returning at (2 + lines - 1) + kLatency + 1, then the
    // kRowAcquireCycles acquire path, then one cycle per REMAINING group.
    struct Case { uint32_t row_bytes; uint32_t lines; uint32_t groups; };
    const Case cases[] = {
        {kWriteGroupBytes,     1, 1},
        {2 * kWriteGroupBytes, 2, 2},
        {4 * kWriteGroupBytes, 4, 4},
    };
    for (const Case& c : cases) {
        CAPTURE(c.row_bytes);
        CopyFixture f;
        const DispatchInput d = CopyFixture::make_desc(
            0, 0x1000, 0x0000, c.row_bytes, 1, c.row_bytes);
        const auto completions = f.run_until_completions({d}, 1);
        REQUIRE(completions.size() == 1);
        const uint64_t last_response =
            kFirstIssueCycle + (c.lines - 1) + kLatency + 1;
        CHECK(f.stats.copy_line_reads == c.lines);
        CHECK(completions[0] ==
              last_response + kRowAcquireCycles + (c.groups - 1));
        CHECK(f.stats.copy_rows_written == 1);
    }
}

// ---------------------------------------------------------------------------
// Claim: RESIDENT line buffers never exceed copy_engine_max_inflight (spec
// sec 4.6.2, Line buffers). A buffer is claimed when its line read issues and
// released when the ROW it covers has been WRITTEN -- not when its response
// returns -- so current_inflight_lines() is a residency count and the budget
// bounds resident lines, not outstanding reads. The response-id range
// [num_mshrs, num_mshrs + max_inflight) is exactly that wide, so a walker that
// ignored the budget would index outside its own slot file.
//
// The bound must also be TIGHT: the peak reaches the configured value, so
// this is a real constraint rather than a vacuous one.
//
// Here the two readings coincide -- a freely granted write port retires rows
// as fast as their lines land. The case below pulls them apart.
// ---------------------------------------------------------------------------
TEST_CASE("CopyEngine: resident line buffers are capped by "
          "copy_engine_max_inflight",
          "[copy][engine]") {
    for (uint32_t inflight : {1u, 2u, 4u, 8u}) {
        CAPTURE(inflight);
        // A long descriptor (16 rows x one line each) plus a memory latency
        // well above the budget guarantees the walker saturates it.
        CopyFixture f(inflight, kFifoDepth, /*latency=*/12);
        const DispatchInput d =
            CopyFixture::make_desc(0, 0x1000, 0x0000, kLine, 16, kLine);
        uint32_t peak = 0;
        for (uint64_t i = 0; i < 2000 && f.stats.copy_descriptors_completed == 0;
             ++i) {
            if (i == 0) {
                f.tick(&d);
            } else {
                f.tick();
            }
            CHECK(f.engine.current_inflight_lines() <= inflight);
            peak = std::max(peak, f.engine.current_inflight_lines());
        }
        CHECK(f.stats.copy_descriptors_completed == 1);
        CHECK(f.stats.copy_line_reads == 16);
        CHECK(peak == inflight);
        // Fully released only the row-write path can achieve: every buffer is
        // free and no row is left half-written.
        CHECK(f.engine.current_inflight_lines() == 0);
        CHECK(f.engine.current_pending_rows() == 0);
    }
}

// ---------------------------------------------------------------------------
// Claim: the budget is RESIDENCY, not outstanding reads (spec sec 4.6.2, Line
// buffers) -- a buffer is released when the row it covers has been written,
// not when its response returns, and "a row's whole covering set is held
// simultaneously".
//
// The two readings are indistinguishable while rows retire promptly, so this
// case pulls them apart: an unrelated SIMT store holds the scratchpad write
// ports through a long bank-conflict serialization (spec sec 5.7), the engine
// cannot take the write-port grant, and no row can be written. Every buffer
// whose response has already come back therefore STAYS claimed, residency
// saturates at max_inflight, and the walker stops issuing -- with the
// descriptor's remaining rows untouched and nothing outstanding in memory.
//
// Under the outstanding-reads reading the engine would free each buffer as its
// response landed and walk the rest of the descriptor's reads out during the
// same window (copy_line_reads would climb to kRows and residency would fall
// to zero) -- which is precisely the behavior sec 2.7.2's row-capacity rule
// assumes to be impossible when it faults a row that spans more lines than the
// file holds.
// ---------------------------------------------------------------------------
TEST_CASE("CopyEngine: a denied write port pins residency at the budget and "
          "stops the walker",
          "[copy][engine][smem]") {
    constexpr uint32_t kRows = 16;        // far more rows than the budget
    constexpr uint32_t kDenyDegree = 32;  // the store's bank-conflict degree
    DeniedPortFixture f;

    // Cycle 1: the store enters the scratchpad FIFO and the copy descriptor is
    // accepted. Cycle 2: the store is head-visible (spec sec 5.7 admits it at
    // push + 2). Cycle 3: the store pops -- long before the engine's first
    // row is ready -- and owns the write ports for its word-serial drain
    // (kBramLatency + 2 * kDenyDegree + 2 cycles), while the engine issues
    // its first line read.
    f.push_smem(make_conflicting_store(/*warp_id=*/1, kDenyDegree));
    const DispatchInput d =
        CopyFixture::make_desc(0, 0x1000, 0x0000, kLine, kRows, kLine);
    f.tick(&d);
    f.tick();
    f.tick();
    REQUIRE(f.smem.current_write_port_busy());

    // Run until the buffer file is full: one read issues per cycle, so this is
    // kInflight cycles. The loop bound is generous.
    for (uint64_t i = 0; i < 50 && f.engine.current_inflight_lines() < kInflight;
         ++i) {
        f.tick();
    }
    REQUIRE(f.engine.current_inflight_lines() == kInflight);
    REQUIRE(f.smem.current_write_port_busy());

    // Let every issued response come back. copy_mem_wait_cycles counts "has
    // work, wrote no row this cycle, and a line read is still outstanding", so
    // its going quiet is the direct evidence that the row window is fully
    // returned and only the write port is missing.
    for (uint64_t i = 0; i < 2 * kLatency + 4; ++i) f.tick();
    const uint64_t mem_wait_before = f.stats.copy_mem_wait_cycles;
    const uint64_t reads_before = f.stats.copy_line_reads;
    REQUIRE(reads_before == kInflight);
    REQUIRE(f.smem.current_write_port_busy());

    // The denial window: residency pinned at the budget, not one further read
    // issued, no row written, no grant taken, nothing outstanding.
    uint64_t denied_cycles = 0;
    const uint64_t hist_before = f.stats.copy_inflight_histogram[kInflight];
    while (f.smem.current_write_port_busy() && denied_cycles < 60) {
        f.tick();
        ++denied_cycles;
        CHECK(f.engine.current_inflight_lines() == kInflight);
        CHECK(f.engine.current_pending_rows() == kInflight);
        CHECK(f.stats.copy_line_reads == reads_before);
        CHECK(f.stats.copy_rows_written == 0);
        CHECK_FALSE(f.engine.current_smem_write_owned());
    }
    CHECK(denied_cycles > 0);
    CHECK(f.stats.copy_mem_wait_cycles == mem_wait_before);
    // The same claim read off the counter track: every denied cycle was spent
    // at full occupancy.
    CHECK(f.stats.copy_inflight_histogram[kInflight] - hist_before
          == denied_cycles);

    // Once the port frees, the held buffers are released row by row and the
    // walker resumes -- no line lost, none issued twice.
    for (uint64_t i = 0; i < 2000 && f.stats.copy_descriptors_completed == 0;
         ++i) {
        f.tick();
        CHECK(f.engine.current_inflight_lines() <= kInflight);
    }
    CHECK(f.stats.copy_descriptors_completed == 1);
    CHECK(f.stats.copy_line_reads == kRows);
    CHECK(f.stats.copy_rows_written == kRows);
    CHECK(f.engine.current_inflight_lines() == 0);
}

// ---------------------------------------------------------------------------
// Claim: descriptors complete strictly in ARRIVAL order, at most one per
// cycle (spec sec 4.6.2 Completion + its RTL obligation). Out-of-order
// retirement would silently break CPWAIT imm > 0 with no functional symptom,
// so the ordering is asserted directly on the per-warp counter decrements.
//
// Descriptor 0 (warp 0) is long (8 rows); descriptor 1 (warp 1) is a single
// row. A walker that ran ahead into the second descriptor -- or a completion
// path that retired short descriptors early -- would decrement warp 1 first.
// ---------------------------------------------------------------------------
TEST_CASE("CopyEngine: descriptors complete in arrival order, at most one per "
          "cycle",
          "[copy][engine]") {
    CopyFixture f;
    const DispatchInput slow =
        CopyFixture::make_desc(0, 0x1000, 0x0000, kLine, 8, kLine);
    const DispatchInput fast =
        CopyFixture::make_desc(1, 0x8000, 0x2000, kLine, 1, kLine);

    bool warp0_cleared = false;
    // Warp 1's counter reads 0 until its own descriptor is issued, so the
    // ordering claim is only meaningful once it has been observed nonzero.
    bool warp1_armed = false;
    uint64_t prev_completions = 0;
    for (uint64_t i = 0; i < 2000 && f.stats.copy_descriptors_completed < 2;
         ++i) {
        if (i == 0) {
            f.tick(&slow);
        } else if (i == 1) {
            f.tick(&fast);
        } else {
            f.tick();
        }
        // At most one completion per cycle.
        CHECK(f.stats.copy_descriptors_completed - prev_completions <= 1);
        prev_completions = f.stats.copy_descriptors_completed;
        if (f.scoreboard.current_outstanding_copy(0) == 0) warp0_cleared = true;
        if (f.scoreboard.current_outstanding_copy(1) != 0) warp1_armed = true;
        // Warp 1's descriptor can never retire before warp 0's.
        if (warp1_armed && f.scoreboard.current_outstanding_copy(1) == 0) {
            CHECK(warp0_cleared);
        }
    }
    CHECK(warp1_armed);
    CHECK(f.stats.copy_descriptors_completed == 2);
    CHECK(f.stats.copy_rows_written == 9);
    CHECK(f.scoreboard.current_outstanding_copy(0) == 0);
    CHECK(f.scoreboard.current_outstanding_copy(1) == 0);
}

// ---------------------------------------------------------------------------
// Claim: the engine is a canonical FROZEN unit (spec sec 4.6.2 / 4.7). On a
// FROZEN cycle -- one produced by an UNRELATED writeback collision, a load
// preempting a due fixed writeback, which has nothing to do with the copy
// path -- no row advances and no completion fires; the completion lands on
// the very next running cycle, never lost and never doubled.
//
// The test forces the coincidence directly. The stall is REGISTERED, so the
// collision is raised on the cycle BEFORE the one the closed-form derivation
// says the completion is due; that due cycle is then the frozen one. Raising
// it on the due cycle itself would leave the engine running there and the
// test would pass with the freeze gate removed entirely.
// ---------------------------------------------------------------------------
TEST_CASE("CopyEngine: a writeback-stall freeze holds the completion for "
          "exactly one cycle",
          "[copy][engine]") {
    CopyFixture f;
    const DispatchInput d =
        CopyFixture::make_desc(0, 0x1000, 0x0000, kLine, 1, kLine);

    // Run up to two cycles short of the due cycle, leaving one cycle to raise
    // the collision on.
    f.tick(&d);
    while (f.cycle < kOneRowOneGroupCompletion - 2) f.tick();

    // The collision cycle: a RUNNING cycle for the engine, which registers
    // the freeze for the due cycle below.
    f.tick(nullptr, /*collide=*/true);
    REQUIRE(f.cycle == kOneRowOneGroupCompletion - 1);
    CHECK(f.stats.fixed_writeback_preempted_cycles == 1);
    CHECK(f.stats.writeback_frozen_cycles == 0);
    REQUIRE(f.stats.copy_descriptors_completed == 0);
    // The grant was staged the cycle after the response pop and is committed
    // now -- the formatter is still priming, so nothing has been written.
    REQUIRE(f.engine.current_smem_write_owned());

    // The due cycle, frozen: nothing advances.
    f.tick();
    REQUIRE(f.cycle == kOneRowOneGroupCompletion);
    CHECK(f.stats.writeback_frozen_cycles == 1);
    CHECK(f.stats.fixed_writeback_preempted_cycles == 1);  // no second collision
    CHECK(f.stats.copy_descriptors_completed == 0);
    CHECK(f.stats.copy_rows_written == 0);
    CHECK(f.scoreboard.current_outstanding_copy(0) == 1);
    // The grant HOLDS across the freeze -- the engine still owns the ports,
    // it simply made no progress.
    CHECK(f.engine.current_smem_write_owned());

    // The next running cycle re-evaluates identically and completes.
    f.tick();
    CHECK(f.stats.writeback_frozen_cycles == 1);  // the freeze lasted one cycle
    CHECK(f.stats.copy_descriptors_completed == 1);
    CHECK(f.stats.copy_rows_written == 1);
    CHECK(f.scoreboard.current_outstanding_copy(0) == 0);
}

// ---------------------------------------------------------------------------
// Claim: the command FIFO holds descriptors from every warp in arrival order
// and drains completely; fifo occupancy accessors track it (the scheduler's
// copy-FIFO occupancy gate, spec sec 4.3, reads exactly these).
// ---------------------------------------------------------------------------
TEST_CASE("CopyEngine: the command FIFO accepts, queues, and drains every "
          "descriptor",
          "[copy][engine]") {
    CopyFixture f;
    std::vector<DispatchInput> descs;
    for (uint32_t i = 0; i < 4; ++i) {
        descs.push_back(CopyFixture::make_desc(i, 0x1000 + 0x400 * i,
                                               0x0000 + 0x200 * i, kLine, 2,
                                               kLine));
    }
    CHECK(f.engine.current_fifo_capacity() == kFifoDepth);
    CHECK(f.engine.current_fifo_size() == 0);
    CHECK(f.engine.current_fifo_pushes() == 0);

    const auto completions = f.run_until_completions(descs, descs.size());
    REQUIRE(completions.size() == descs.size());
    CHECK(f.engine.current_fifo_pushes() == descs.size());
    CHECK(f.engine.current_fifo_size() == 0);
    CHECK_FALSE(f.engine.current_busy());
    CHECK(f.stats.copy_rows_written == 2 * descs.size());
    CHECK(f.stats.copy_line_reads == 2 * descs.size());
    for (uint32_t i = 0; i < 4; ++i) {
        CHECK(f.scoreboard.current_outstanding_copy(i) == 0);
    }
    // Completions are strictly increasing in time (in-order retirement).
    for (size_t i = 1; i < completions.size(); ++i) {
        CHECK(completions[i] > completions[i - 1]);
    }
}

// ---------------------------------------------------------------------------
// Claim: copy_mem_wait_cycles isolates the memory-latency exposure -- busy
// cycles on which no row was written while a line read was outstanding. It is
// the counter the deeper in-flight budget exists to shrink, so raising
// copy_engine_max_inflight on a multi-row descriptor must reduce it while the
// row/line/descriptor totals stay identical.
// ---------------------------------------------------------------------------
TEST_CASE("CopyEngine: a deeper in-flight budget cuts memory-wait cycles "
          "without changing the work done",
          "[copy][engine]") {
    // CopyFixture is non-movable (it owns RegisteredStage members), so the
    // helper reports the one number of interest rather than the fixture.
    auto mem_wait_for = [](uint32_t inflight) {
        CopyFixture f(inflight, kFifoDepth, /*latency=*/12);
        const DispatchInput d =
            CopyFixture::make_desc(0, 0x1000, 0x0000, kLine, 16, kLine);
        const auto completions = f.run_until_completions({d}, 1);
        REQUIRE(completions.size() == 1);
        CHECK(f.stats.copy_rows_written == 16);
        CHECK(f.stats.copy_line_reads == 16);
        return static_cast<uint64_t>(f.stats.copy_mem_wait_cycles);
    };
    const uint64_t narrow_wait = mem_wait_for(1);
    const uint64_t wide_wait = mem_wait_for(8);
    CHECK(wide_wait < narrow_wait);
}

// ---------------------------------------------------------------------------
TEST_CASE("CopyEngine: both statistics reports carry the line-buffer "
          "residency histogram",
          "[copy][stats]") {
    // A histogram the engine fills but no report prints is invisible to every
    // run that is not a unit test.
    Stats stats;
    stats.copy_inflight_histogram[0] = 5;
    stats.copy_inflight_histogram[8] = 3;

    std::ostringstream json;
    stats.report_json(json, 4);
    std::string expected = "\"copy_inflight_histogram\": [5";
    for (size_t b = 1; b < Stats::kCopyInflightHistBins; ++b) {
        expected += b == 8 ? ", 3" : ", 0";
    }
    expected += "]";
    CHECK(json.str().find(expected) != std::string::npos);

    std::ostringstream text;
    stats.report(text, 4);
    CHECK(text.str().find("Line-buffer residency:     8 cycles\n") != std::string::npos);
    CHECK(text.str().find("  resident  0:            5\n") != std::string::npos);
    CHECK(text.str().find("  resident  8:            3\n") != std::string::npos);
}
