// Composed end-to-end pins for the global-memory path: AGEN -> addr FIFO ->
// coalescer -> L1 controller/MSHR/data array -> transport -> gather file,
// driven one cycle at a time at the ARCHITECTURAL geometry (spec §5.1-§5.6).
//
// Every other memory test in the suite pins one edge of this chain. These four
// cases pin the whole chain as an equality, so a datapath that is faster OR
// slower anywhere inside it fails here even when each local edge still agrees
// with its own test. The functional model pre-populates every value the path
// moves, so nothing below asserts on data: each milestone is a cycle index of
// a committed observable that only a working schedule can produce.
//
// ── Geometry ───────────────────────────────────────────────────────────────
//   8 AGU lanes            -> BEATS = ceil(32/8) = 4 (§5.1)
//   line_port_beat_lanes 8 -> the banked quarter port, four beats per
//                             whole-warp crossing (§5.3)
//   banked PHASED/QUARTER  -> the architectural fixed phased walk; a
//                             quarter-aligned fully-coalesced warp puts each
//                             lane phase inside exactly one quarter, so
//                             N = sum_p max(1, quarters touched) = 4
//   fixed-latency backend, 8 cycles
//
// ── Cycle convention ───────────────────────────────────────────────────────
// `ldst.accept()` stages the op; tick 1 is the first cycle of the AGU walk —
// i.e. the cycle the AGU accepts. A milestone's index is the tick after which
// its committed observable is first readable (first-observable-after-tick).
// Deltas between milestones are the robust quantity; the origin is stated
// here so the absolute constants below are unambiguous.

#include "catch.hpp"

#include "gpu_sim/timing/cache.h"
#include "gpu_sim/timing/coalescing_unit.h"
#include "gpu_sim/timing/ldst_unit.h"
#include "gpu_sim/timing/load_gather_buffer.h"
#include "gpu_sim/timing/memory_interface.h"
#include "gpu_sim/stats.h"
#include "ldst_dispatch_helpers.h"

#include <array>
#include <cstdint>

using namespace gpu_sim;

namespace {

constexpr uint32_t LINE_SIZE = 128;
constexpr uint32_t CACHE_SIZE = 4096;
constexpr uint32_t NUM_MSHRS = 4;
constexpr uint32_t WB_DEPTH = 4;
constexpr uint32_t NUM_WARPS = 4;
constexpr uint32_t MEM_LATENCY = 8;
constexpr uint32_t AGU_LANES = 8;
constexpr uint32_t PORT_BEAT_LANES = 8;

// The two beat counts the schedules below are built from, derived rather
// than written down: the AGU's lane-slice count and the lane<->line network's
// whole-warp charge.
constexpr uint32_t AGEN_BEATS = (WARP_SIZE + AGU_LANES - 1) / AGU_LANES;   // 4
constexpr uint32_t PORT_BEATS = WARP_SIZE / PORT_BEAT_LANES;               // 4

// ── The front-end schedule, hand-derived from §5.1 and §5.2 ────────────────
// With A the cycle the AGU accepts (tick 1 here):
//
//   A .. A+BEATS-1        the beat selects            (§5.1)
//   A+BEATS               the drain cycle — the walk occupies BEATS+1 cycles
//                                                     (LSU_AGEN_DRAIN_CYCLES)
//   A+BEATS+1             the meta record reaches the decoupling FIFO
//                                                     (LSU_AGEN_META_PUSH_LAG_CYCLES)
//   A+BEATS+2 = X         the show-ahead head is visible to a free slot
//   X                     the coalescer's start decision
//                                                     (LSU_COAL_START_DECISION_CYCLES)
//   X+1 .. X+BEATS        the unload beats; the last carries the meta pop
//   X+BEATS+1, X+BEATS+2  ELECT, MATCH                (LSU_COAL_ELECTION_CYCLES)
//   X+BEATS+3             the line request stands at the cache's client face
//
// The two offsets below are §5.1's meta-push row and §5.2's own X-relative
// table read literally; LSU_AGEN_DRAIN_CYCLES and LSU_COAL_START_DECISION_CYCLES
// are the cycles *inside* those spans (the drain that makes the walk BEATS+1,
// and the gap that puts the first unload beat at X+1), so they are not
// separate terms here.
//
//   meta push    = A + BEATS + META_PUSH_LAG            = A + 5
//   X            = meta push + SHOW_AHEAD               = A + 6
//   client face  = X + BEATS + ELECTION + REGISTERED_EDGE = A + 13
constexpr uint32_t FIFO_SHOW_AHEAD_CYCLES = 1;
constexpr uint32_t REGISTERED_CMD_EDGE_CYCLES = 1;
constexpr uint32_t AGU_ACCEPT_TO_CLIENT_FACE =
    AGEN_BEATS + LSU_AGEN_META_PUSH_LAG_CYCLES + FIFO_SHOW_AHEAD_CYCLES +
    AGEN_BEATS + LSU_COAL_ELECTION_CYCLES + REGISTERED_CMD_EDGE_CYCLES;
static_assert(AGU_ACCEPT_TO_CLIENT_FACE == 13,
              "front-end cold start is 13 cycles at the default geometry");

// The cycle the command is accepted, as a tick index under the convention
// above: the AGU accept cycle is tick 1.
constexpr uint32_t CMD_ACCEPT_TICK = 1 + AGU_ACCEPT_TO_CLIENT_FACE;   // 14

std::array<uint32_t, WARP_SIZE> quarter_aligned_line(uint32_t line) {
    // Unit stride from a line-aligned base: lane phase p (lanes 8p..8p+7)
    // covers bytes [32p, 32p+32) of the line, which is exactly quarter p, so
    // the §5.3 phased walk costs its four-beat floor and nothing more.
    std::array<uint32_t, WARP_SIZE> addrs{};
    for (uint32_t i = 0; i < WARP_SIZE; ++i) {
        addrs[i] = line * LINE_SIZE + i * 4;
    }
    return addrs;
}

// The whole global-memory path, evaluated in TimingModel::tick()'s order. The
// writeback arbiter is deliberately absent: `current_has_result()` — the
// gather file's writeback REQUEST standing with its data face stable — is the
// milestone §5.2.1 defines, and the arbiter edge past it is §4.7's.
struct PathFixture {
    Stats stats;
    FixedLatencyMemory mem_if{MEM_LATENCY, stats};
    LoadGatherBufferFile gather_file{NUM_WARPS, stats};
    RegFifo<MemoryResponse> mem_responses{};
    RegFifo<MemoryResponse> mem_write_acks{};
    L1Cache cache;
    LdStUnit ldst{AGU_LANES, 4, stats};
    CoalescingUnit coal;
    RegFifo<AddrGenFIFOEntry> addr_gen_fifo{};
    // Stand-in for the writeback arbiter, off while a writeback request is
    // itself the milestone under measurement.
    bool consume_gather = true;
    uint64_t tick_index = 0;

    PathFixture()
        : cache(CACHE_SIZE, LINE_SIZE, NUM_MSHRS, WB_DEPTH, mem_if, gather_file,
                stats, PORT_BEAT_LANES),
          coal(ldst, cache, gather_file, LINE_SIZE, stats,
               /*l1_banked_line_port=*/true, L1BankMap::QUARTER,
               L1BankPacking::PHASED) {
        ldst.set_addr_gen_fifo(&addr_gen_fifo);
        coal.set_addr_gen_fifo(&addr_gen_fifo);
        mem_if.set_response_queues(&mem_responses, &mem_write_acks);
    }

    void tick() {
        // No ldst.seed_next(): the AGU's registers are plain Reg<T>, so its own
        // commit() already leaves next == current, and seeding at the top of
        // the tick would discard an accept() staged between ticks — the
        // production sweep calls accept() from inside evaluate(), after the
        // seed.
        gather_file.seed_next();
        coal.seed_next();
        gather_file.evaluate();
        cache.evaluate();
        ldst.evaluate();
        coal.evaluate();
        mem_if.evaluate_fabric();
        mem_if.evaluate_dram();
        cache.drain_write_buffer();
        if (consume_gather && gather_file.current_has_result()) {
            (void)gather_file.consume_result();
        }
        ldst.commit();
        coal.commit();
        cache.commit();
        mem_if.commit();
        gather_file.commit();
        addr_gen_fifo.commit();
        mem_responses.commit();
        mem_write_acks.commit();
        ++tick_index;
    }

    void run(uint32_t cycles) {
        for (uint32_t i = 0; i < cycles; ++i) tick();
    }

    // Present an op to the AGU. The staged accept is consumed by the very next
    // tick's ldst.evaluate(), which is therefore the AGU's accept cycle.
    void accept_load(uint32_t warp, uint8_t dest, uint32_t line) {
        ldst.accept(make_load_dispatch(warp, dest, quarter_aligned_line(line)),
                    tick_index);
    }
    void accept_store(uint32_t warp, uint32_t line) {
        ldst.accept(make_store_dispatch(warp, quarter_aligned_line(line)),
                    tick_index);
    }

    // Bring `line` into the cache and retire the load that fetched it, leaving
    // the whole path idle.
    void install_line(uint32_t line, uint32_t warp) {
        accept_load(warp, /*dest=*/1, line);
        run(8 * MEM_LATENCY + 16 * WARP_SIZE);
        REQUIRE_FALSE(gather_file.current_file_busy());
        REQUIRE(cache.is_idle());
        REQUIRE(coal.is_idle());
        tick_index = 0;
    }

    // Tick until `probe` first reports true, asserting it was false on every
    // earlier tick. Returns the tick index of the first true observation.
    template <typename Probe>
    uint32_t first_tick_where(Probe probe, uint32_t budget) {
        REQUIRE_FALSE(probe());
        for (uint32_t i = 0; i < budget; ++i) {
            tick();
            if (probe()) return static_cast<uint32_t>(tick_index);
        }
        FAIL("milestone never observed within the budget");
        return 0;
    }
};

}  // namespace

// ─────────────────────────────────────────────────────────────────────────────
// The front-end cold start, on its own. Everything below inherits it.
// ─────────────────────────────────────────────────────────────────────────────

// A cold entry's first line request stands at the cache's client face exactly
// AGU_ACCEPT_TO_CLIENT_FACE cycles after the AGU accepts. Derived above from
// §5.1's BEATS+1 walk plus the FIFO's show-ahead cycle plus §5.2's X-relative
// table; an AGU that pushed its meta a cycle early, a fall-through FIFO, or a
// coalescer that elected in one cycle instead of two all read short here.
TEST_CASE("Memory path: a cold entry reaches the cache client face 13 cycles after the AGU accept",
          "[memory_path][composed]") {
    PathFixture f;
    f.accept_load(/*warp=*/0, /*dest=*/5, /*line=*/1);

    const uint32_t accepted = f.first_tick_where(
        [&] { return f.cache.next_cmd_ready(); }, /*budget=*/64);

    CHECK(accepted == CMD_ACCEPT_TICK);
    CHECK(accepted == 14u);
    // One line request for the whole warp: the phased walk's four-beat floor
    // is what the following cases charge.
    CHECK(f.stats.total_line_requests == 1);
    CHECK(f.stats.unique_lines_histogram[0] == 1);
    CHECK(f.stats.l1_fixed_phase_histogram_quarter[0] == 1);  // index 0 == 4 beats
}

// ─────────────────────────────────────────────────────────────────────────────
// The four composed equalities.
// ─────────────────────────────────────────────────────────────────────────────

// Cold load miss -> the external read leaves the transport.
//
//   accept at C = 14 (above)
//   the miss disposition is registered with its verdict and the MSHR file
//   allocates at C + L1_ACT_LATENCY_CYCLES = 17, pushing the primary's read
//   the transport's read-ordering screen costs the head one warm-up cycle
//   (§5.6.1), so the read is submitted at 18.
TEST_CASE("Memory path: a cold miss submits its external read 18 cycles after the AGU accept",
          "[memory_path][composed]") {
    PathFixture f;
    f.accept_load(/*warp=*/0, /*dest=*/5, /*line=*/1);

    const uint32_t submitted = f.first_tick_where(
        [&] { return f.stats.external_memory_reads > 0; }, /*budget=*/64);

    constexpr uint32_t kScreenWarmUpCycles = 1;
    CHECK(submitted == CMD_ACCEPT_TICK + L1_ACT_LATENCY_CYCLES + kScreenWarmUpCycles);
    CHECK(submitted == 18u);
    CHECK(f.stats.read_screen_hold_cycles == 0);   // nothing buffered to match
    CHECK(f.cache.active_mshr_count() == 1);
}

// Load hit -> the gather file's writeback request stands.
//
//   accept at C = 14
//   the act wins the array command rank and is granted the network at
//   C + L1_CLIENT_GRANT_LATENCY_CYCLES = 18
//   the array answers a GATHER at G + N + L1_ARRAY_RESULT_TRAIL_CYCLES
//   = 18 + 4 + 3 = 25 — the cycle the slots become visible atomically
//   the registered completion level plus §5.2.1's pick and two-cycle value
//   read put the request at 25 + LSU_GATHER_WB_REQUEST_CYCLES = 28.
TEST_CASE("Memory path: a load hit's writeback request stands 28 cycles after the AGU accept",
          "[memory_path][composed]") {
    PathFixture f;
    f.install_line(/*line=*/1, /*warp=*/0);
    f.consume_gather = false;   // the request itself is the milestone
    const uint64_t reads_before = f.stats.external_memory_reads;

    f.accept_load(/*warp=*/1, /*dest=*/6, /*line=*/1);
    const uint32_t wb = f.first_tick_where(
        [&] { return f.gather_file.current_has_result(); }, /*budget=*/64);

    CHECK(wb == CMD_ACCEPT_TICK + L1_CLIENT_GRANT_LATENCY_CYCLES + PORT_BEATS +
                    L1_ARRAY_RESULT_TRAIL_CYCLES + LSU_GATHER_WB_REQUEST_CYCLES);
    CHECK(wb == 28u);
    CHECK(f.stats.load_hits == 1);
    CHECK(f.stats.external_memory_reads == reads_before);   // nothing refetched
}

// Cold load miss -> the gather file's writeback request stands. This is the
// full serial path, and the only case that exercises the split between an
// install and the delivery it does NOT perform (§5.3.1).
//
//   read submitted at 18; the transport admits it the next cycle and the
//   fixed backend counts MEM_LATENCY, so the response is staged at
//   19 + 8 - 1 = 26 and presented to the cache at B = 27
//   the fill FSM's descriptor read, line-address rank and pin-defer verdict
//   plus the array command rank grant the INSTALL at
//   B + L1_FILL_ARBITRATION_CYCLES + L1_RANK_LATENCY_CYCLES = 32
//   the install completes at 32 + 4 + 3 = 39; it EXTRACTS NOTHING
//   the primary's own GATHER replay is granted at 39 + 1 = 40 and its lanes
//   land at 40 + 4 + 3 = 47
//   the writeback request follows at 47 + 3 = 50.
TEST_CASE("Memory path: a cold miss's writeback request stands 50 cycles after the AGU accept",
          "[memory_path][composed]") {
    PathFixture f;
    f.consume_gather = false;
    f.accept_load(/*warp=*/0, /*dest=*/5, /*line=*/1);

    const uint32_t wb = f.first_tick_where(
        [&] { return f.gather_file.current_has_result(); }, /*budget=*/128);

    constexpr uint32_t kScreenWarmUpCycles = 1;
    constexpr uint32_t kTransportAdmitCycles = 1;
    // The cycle the fill FSM takes the line off the response queue.
    constexpr uint32_t kResponseVisible =
        CMD_ACCEPT_TICK + L1_ACT_LATENCY_CYCLES + kScreenWarmUpCycles +
        kTransportAdmitCycles + MEM_LATENCY;
    static_assert(kResponseVisible == 27, "B is the response-visible cycle");
    constexpr uint32_t kInstallGrant =
        kResponseVisible + L1_FILL_ARBITRATION_CYCLES + L1_RANK_LATENCY_CYCLES;
    constexpr uint32_t kInstallComplete =
        kInstallGrant + PORT_BEATS + L1_ARRAY_RESULT_TRAIL_CYCLES;
    constexpr uint32_t kReplayGrant = kInstallComplete + L1_REPLAY_RANK_CYCLES;
    constexpr uint32_t kLanesLand =
        kReplayGrant + PORT_BEATS + L1_ARRAY_RESULT_TRAIL_CYCLES;

    CHECK(wb == kLanesLand + LSU_GATHER_WB_REQUEST_CYCLES);
    CHECK(wb == 50u);
    CHECK(f.stats.load_misses == 1);
    CHECK(f.stats.external_memory_reads == 1);
    // The chain pin the install set is released by the primary's own drain,
    // which is the release this schedule's tail waited on.
    CHECK(f.cache.active_mshr_count() == 0);
}

// Store -> the write-through record reaches the external port.
//
//   accept at C = 14; the compose is granted at C + 4 = 18
//   the compose tap stages the record at G + N + L1_STORE_RECORD_TRAIL_CYCLES
//   = 18 + 4 + 4 = 26
//   the write buffer is registered and not fall-through (§5.3.2), so the
//   drain submits it at 27.
//
// A written-around store miss is used because it needs no warm-up and pays
// exactly the resident store's charge (§5.3 *Write miss*).
TEST_CASE("Memory path: a store's write-through submits 27 cycles after the AGU accept",
          "[memory_path][composed]") {
    PathFixture f;
    f.accept_store(/*warp=*/0, /*line=*/1);

    const uint32_t submitted = f.first_tick_where(
        [&] { return f.stats.external_memory_writes > 0; }, /*budget=*/64);

    constexpr uint32_t kWriteBufferRegisteredCycles = 1;
    CHECK(submitted == CMD_ACCEPT_TICK + L1_CLIENT_GRANT_LATENCY_CYCLES +
                           PORT_BEATS + L1_STORE_RECORD_TRAIL_CYCLES +
                           kWriteBufferRegisteredCycles);
    CHECK(submitted == 27u);
    CHECK(f.stats.write_around_store_misses == 1);
    CHECK(f.stats.external_memory_reads == 0);    // a store miss fetches nothing
    CHECK(f.cache.active_mshr_count() == 0);      // and allocates nothing
}
