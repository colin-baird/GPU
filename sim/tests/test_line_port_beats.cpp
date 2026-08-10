// Adversarial tests for the shared lane<->line network of the L1 cache
// (spec §5.3.1 *Port model*, §5.2.1 gather-buffer apply semantics, §5.5 store
// write-through push timing).
//
// Every operation that crosses the lane/line boundary -- load-hit extraction,
// fill extraction, secondary-chain drain, and the store-side line compose --
// occupies one shared beat-serialized network. At the architectural banked
// quarter port the charge is the phased walk's beat count (floor 4, spec
// §5.3); at the unbanked anchor it is `WARP_SIZE / line_port_beat_lanes`
// consecutive cycles, unconditionally. Either way the operation's
// architectural effect (the gather-buffer write, the write-buffer push) lands
// on the final beat. Most cases below run the network at 8 lanes per beat
// with the unbanked charge (four beats per operation); the cases about the
// one-beat (32-lane) anchor or a carried banked packing say so.
//
// These are timing tests: the functional model pre-populates every value the
// cache moves, so an assertion on "the right data eventually arrived" would
// pass against a network stubbed to zero cycles. Each case therefore binds to
// a cycle index, an eligibility flag, or a counter that only a working beat
// sequencer can produce.

#include "catch.hpp"
#include "gpu_sim/config.h"
#include "gpu_sim/functional/functional_model.h"
#include "gpu_sim/timing/cache.h"
#include "gpu_sim/timing/coalescing_unit.h"
#include "gpu_sim/timing/ldst_unit.h"
#include "gpu_sim/timing/load_gather_buffer.h"
#include "gpu_sim/timing/memory_interface.h"
#include "gpu_sim/timing/timing_model.h"
#include "gpu_sim/stats.h"
#include "ldst_dispatch_helpers.h"
#include "rv32_encode.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

using namespace gpu_sim;

namespace {

constexpr uint32_t CACHE_SIZE = 4096;
constexpr uint32_t LINE_SIZE = 128;
constexpr uint32_t NUM_MSHRS = 8;
constexpr uint32_t WB_DEPTH = 8;
constexpr uint32_t NUM_WARPS = 4;
constexpr uint32_t MEM_LATENCY = 6;
constexpr uint32_t FULL_MASK = 0xFFFFFFFFu;

// The architectural network width: 8 lanes per beat, four beats per
// operation at the unbanked floor. WIDE_LANES is the degenerate one-beat
// (WARP_SIZE-lane) regression anchor -- one beat per operation, where the
// beat sequencer never holds a grant back.
constexpr uint32_t NARROW_LANES = 8;
constexpr uint32_t NARROW_BEATS = WARP_SIZE / NARROW_LANES;
constexpr uint32_t WIDE_LANES = WARP_SIZE;

// Distinct lines mapping to distinct sets (32 sets at these geometry
// constants), so a pin or a fill on one never interferes with another.
constexpr uint32_t LINE_A = 0;
constexpr uint32_t LINE_B = 1;
constexpr uint32_t LINE_C = 2;

std::array<uint32_t, WARP_SIZE> make_values(uint32_t base) {
    std::array<uint32_t, WARP_SIZE> v{};
    for (uint32_t i = 0; i < WARP_SIZE; ++i) {
        v[i] = base + i;
    }
    return v;
}

// What one cycle of the cache subsystem produced, sampled at the cycle
// boundary (post-commit) exactly where the trace path samples it.
struct CycleObservation {
    bool cmd_ready = false;
    CacheStallReason stall_reason = CacheStallReason::NONE;
    bool fill_event = false;
    uint32_t fill_line = 0;
    bool drain_event = false;
    uint32_t drain_warp = 0;
    uint64_t busy = 0;
    uint64_t wait_fill = 0;
    uint64_t wait_drain = 0;
    uint64_t wait_cmd = 0;
    uint64_t secondary_drains = 0;
    size_t write_buffer_depth = 0;
};

// Cache + gather-buffer + memory subsystem driven one cycle at a time.
//
// The evaluate order mirrors TimingModel::tick(): gather buffer, then cache
// (fill, then secondary drain, then the REGISTERED command slot), then
// memory, then the write-buffer drain. The coalescing unit stages its command
// AFTER cache.evaluate() in the production sweep, so a test stages its
// command between evaluate_phase() and commit_phase() -- the same slot
// position, giving the same one-cycle REGISTERED command delay.
struct PortFixture {
    Stats stats;
    FixedLatencyMemory mem_if{MEM_LATENCY, stats};
    LoadGatherBufferFile gather_file{NUM_WARPS, stats};
    // The response / write-ack FIFOs are TimingModel-owned in production; the
    // fixture owns local ones and commits them in lockstep with mem_if.
    RegFifo<MemoryResponse> mem_responses;
    RegFifo<MemoryResponse> mem_write_acks;
    L1Cache cache;
    // Stands in for the writeback arbiter's consume of a completed gather
    // buffer, so a warp can issue a second load.
    bool consume_gather = true;
    // Disable to hold write-through entries in the buffer, making its depth a
    // cumulative record of what the network has pushed.
    bool drain_writes = true;

    explicit PortFixture(uint32_t beat_lanes = NARROW_LANES,
                         uint32_t num_mshrs = NUM_MSHRS,
                         uint32_t wb_depth = WB_DEPTH)
        : cache(CACHE_SIZE, LINE_SIZE, num_mshrs, wb_depth,
                mem_if, gather_file, stats, beat_lanes) {
        mem_if.set_response_queues(&mem_responses, &mem_write_acks);
    }

    void evaluate_phase() {
        gather_file.seed_next();
        gather_file.evaluate();
        cache.evaluate();
        mem_if.evaluate();
        if (drain_writes) cache.drain_write_buffer();
        if (consume_gather && gather_file.current_has_result()) {
            (void)gather_file.consume_result();
        }
    }

    void commit_phase() {
        cache.commit();
        mem_if.commit();
        gather_file.commit();
        mem_responses.commit();
        mem_write_acks.commit();
    }

    void tick() {
        evaluate_phase();
        commit_phase();
    }

    // `port_beat_cost` follows the command contract: 0 charges the
    // unconditional floor; nonzero is a banked packing, charged as
    // max(floor, packing) at the grant (L1Cache::resolve_port_beats).
    void stage_load(uint32_t line, uint32_t warp, uint32_t lane_mask,
                    const std::array<uint32_t, WARP_SIZE>& values,
                    uint8_t port_beat_cost = 0) {
        cache.set_next_load_cmd(line * LINE_SIZE, warp, lane_mask, values,
                                /*issue_cycle=*/0, /*pc=*/0, /*raw_instruction=*/0,
                                port_beat_cost);
    }

    void stage_store(uint32_t line, uint32_t warp, uint8_t port_beat_cost = 0) {
        cache.set_next_store_cmd(line, warp, /*issue_cycle=*/0, /*pc=*/0,
                                 /*raw_instruction=*/0, port_beat_cost);
    }

    CycleObservation observe() const {
        CycleObservation obs;
        obs.cmd_ready = cache.next_cmd_ready();
        obs.stall_reason = cache.next_cmd_stall_reason();
        obs.fill_event = cache.current_last_fill_event().valid;
        obs.fill_line = cache.current_last_fill_event().line_addr;
        obs.drain_event = cache.current_last_drain_event().valid;
        obs.drain_warp = cache.current_last_drain_event().warp_id;
        obs.busy = stats.line_port_busy_cycles;
        obs.wait_fill = stats.line_port_wait_fill_cycles;
        obs.wait_drain = stats.line_port_wait_drain_cycles;
        obs.wait_cmd = stats.line_port_wait_cmd_cycles;
        obs.secondary_drains = stats.secondary_drain_cycles;
        obs.write_buffer_depth = cache.write_buffer_size();
        return obs;
    }

    // Bring `line` into the cache with a full-warp load miss on `warp`, then
    // run long enough for the fill to install and the gather result to be
    // consumed. Leaves the cache idle and the network free.
    void install_line(uint32_t line, uint32_t warp) {
        evaluate_phase();
        gather_file.claim(warp, /*dest_reg=*/1, 0, 0, 0);
        stage_load(line, warp, FULL_MASK, make_values(0));
        commit_phase();
        for (uint32_t i = 0; i < 4 * MEM_LATENCY + 4 * WARP_SIZE; ++i) {
            tick();
        }
    }
};

// ─── Coalescer-through-cache fixture ────────────────────────────────────────
// Adds the LD/ST unit and the coalescing unit so the producer-side retry
// contract (residual_mask_ advances only on cache ready) can be observed
// against a busy network.

constexpr uint32_t COAL_NUM_MSHRS = 32;

// The load DispatchInput builder comes from ldst_dispatch_helpers.h (shared
// with test_coalescing.cpp). This fixture is deliberately NOT unified with
// that file's CoalFixture: the geometry constants differ (MEM_LATENCY,
// MSHR/write-buffer depths) and this tick() seeds stages at the top and
// auto-consumes completed gather results — both load-bearing for the beat
// arithmetic asserted here (see the header's scope note).
struct CoalPortFixture {
    Stats stats;
    FixedLatencyMemory mem_if{MEM_LATENCY, stats};
    LoadGatherBufferFile gather_file{NUM_WARPS, stats};
    RegFifo<MemoryResponse> mem_responses;
    RegFifo<MemoryResponse> mem_write_acks;
    L1Cache cache;
    LdStUnit ldst{8, 4, stats};
    CoalescingUnit coal;
    RegFifo<AddrGenFIFOEntry> addr_gen_fifo{};

    // The trailing parameters select the banked lane<->line charge for the
    // coalescer, mirroring the SimConfig knobs; the defaults are the
    // unconditional-beat model.
    explicit CoalPortFixture(uint32_t beat_lanes,
                             bool banked_line_port = false,
                             L1BankMap bank_map = L1BankMap::QUARTER,
                             L1BankPacking bank_packing = L1BankPacking::DYNAMIC)
        : cache(CACHE_SIZE, LINE_SIZE, COAL_NUM_MSHRS, WB_DEPTH,
                mem_if, gather_file, stats, beat_lanes),
          coal(ldst, cache, gather_file, LINE_SIZE, stats,
               banked_line_port, bank_map, bank_packing) {
        ldst.set_addr_gen_fifo(&addr_gen_fifo);
        coal.set_addr_gen_fifo(&addr_gen_fifo);
        mem_if.set_response_queues(&mem_responses, &mem_write_acks);
    }

    void tick() {
        gather_file.seed_next();
        coal.seed_next();
        gather_file.evaluate();
        cache.evaluate();
        coal.evaluate();
        mem_if.evaluate();
        cache.drain_write_buffer();
        if (gather_file.current_has_result()) {
            (void)gather_file.consume_result();
        }
        coal.commit();
        cache.commit();
        mem_if.commit();
        gather_file.commit();
        addr_gen_fifo.commit();
        mem_responses.commit();
        mem_write_acks.commit();
    }

    // Push an accepted dispatch through address generation until it reaches
    // the coalescer's FIFO.
    void settle_ldst() { gpu_sim::settle_ldst(ldst, addr_gen_fifo); }
};

// Two-line address pattern: lanes 0..15 on line 0, lanes 16..31 on line 1.
std::array<uint32_t, WARP_SIZE> two_line_addresses() {
    std::array<uint32_t, WARP_SIZE> addrs{};
    for (uint32_t i = 0; i < WARP_SIZE / 2; ++i) {
        addrs[i] = i * 4;
    }
    for (uint32_t i = WARP_SIZE / 2; i < WARP_SIZE; ++i) {
        addrs[i] = LINE_SIZE + (i - WARP_SIZE / 2) * 4;
    }
    return addrs;
}

} // namespace

// ─────────────────────────────────────────────────────────────────────────────
// Claim 1 -- fixed occupancy, no early exit.
// ─────────────────────────────────────────────────────────────────────────────

// A granted hit extraction holds the network for exactly
// WARP_SIZE / line_port_beat_lanes cycles: no new grant is legal on any of the
// intervening cycles, and one is legal on the cycle after the final beat.
//
// A sequencer that released the network early (or one that never claimed it)
// would accept the second command before the fourth cycle; a sequencer that
// held one cycle too long would push the second accept out to a fifth cycle.
TEST_CASE("Cache line port: a hit extraction occupies the network for exactly B cycles",
          "[cache][line_port]") {
    PortFixture f;   // 8 lanes per beat -> 4 beats per operation
    f.install_line(LINE_A, /*warp=*/0);
    REQUIRE(f.cache.is_idle());

    // Stage the first hit load; it is presented to the cache next cycle.
    f.evaluate_phase();
    f.gather_file.claim(/*warp_id=*/1, /*dest_reg=*/3, 0, 0, 0);
    f.stage_load(LINE_A, 1, FULL_MASK, make_values(1000));
    f.commit_phase();
    // Nothing is in flight yet, so the network reports no occupancy.
    REQUIRE(f.cache.next_cmd_stall_reason() == CacheStallReason::NONE);

    // Grant cycle.
    f.evaluate_phase();
    REQUIRE(f.cache.next_cmd_ready());
    const uint64_t busy_at_grant = f.stats.line_port_busy_cycles;
    f.gather_file.claim(/*warp_id=*/2, /*dest_reg=*/4, 0, 0, 0);
    f.stage_load(LINE_A, 2, FULL_MASK, make_values(2000));
    f.commit_phase();

    // Every intervening beat refuses a new command outright.
    for (uint32_t beat = 1; beat < NARROW_BEATS; ++beat) {
        REQUIRE(f.cache.next_cmd_stall_reason() == CacheStallReason::PORT_BUSY);
        const uint64_t waits_before = f.stats.line_port_wait_cmd_cycles;
        f.evaluate_phase();
        REQUIRE_FALSE(f.cache.next_cmd_ready());
        REQUIRE(f.stats.line_port_wait_cmd_cycles == waits_before + 1);
        // One beat of occupancy charged per cycle.
        REQUIRE(f.stats.line_port_busy_cycles == busy_at_grant + beat);
        f.stage_load(LINE_A, 2, FULL_MASK, make_values(2000));   // the coalescer's re-stage
        f.commit_phase();
    }

    // The cycle after the final beat the network is grantable again.
    REQUIRE(f.cache.next_cmd_stall_reason() == CacheStallReason::NONE);
    f.evaluate_phase();
    REQUIRE(f.cache.next_cmd_ready());
    REQUIRE(f.stats.line_port_busy_cycles == busy_at_grant + NARROW_BEATS);
    f.commit_phase();
}

// The beat sequencer is a fixed counter, not a population counter: a hit whose
// lane mask selects a single lane costs exactly what a fully-coalesced 32-lane
// hit costs. A popcount-driven early exit would free the network after one
// beat for the single-lane arm and the two measurements would diverge.
TEST_CASE("Cache line port: a one-lane hit costs the same beats as a 32-lane hit",
          "[cache][line_port]") {
    // Cycles from the accept of a hit carrying `mask` to the accept of the
    // next hit, with the second command re-staged every cycle.
    auto regrant_gap = [](uint32_t mask) {
        PortFixture f;
        f.install_line(LINE_A, /*warp=*/0);

        f.evaluate_phase();
        f.gather_file.claim(/*warp_id=*/1, /*dest_reg=*/3, 0, 0, 0);
        f.stage_load(LINE_A, 1, mask, make_values(1000));
        f.commit_phase();

        f.evaluate_phase();
        REQUIRE(f.cache.next_cmd_ready());
        f.gather_file.claim(/*warp_id=*/2, /*dest_reg=*/4, 0, 0, 0);
        f.stage_load(LINE_A, 2, FULL_MASK, make_values(2000));
        f.commit_phase();

        for (uint32_t gap = 1; gap <= 2 * WARP_SIZE; ++gap) {
            f.evaluate_phase();
            const bool ready = f.cache.next_cmd_ready();
            f.stage_load(LINE_A, 2, FULL_MASK, make_values(2000));
            f.commit_phase();
            if (ready) return gap;
        }
        return 0u;
    };

    const uint32_t single_lane_gap = regrant_gap(0x1u);
    const uint32_t full_warp_gap = regrant_gap(FULL_MASK);
    REQUIRE(single_lane_gap == NARROW_BEATS);
    REQUIRE(full_warp_gap == NARROW_BEATS);
    REQUIRE(single_lane_gap == full_warp_gap);
}

// The same no-early-exit rule on the secondary-drain path, where the plan's
// worst case lives: each chain entry pays its own full grant regardless of how
// many lanes it carries. Measured as the offset from the primary's fill to the
// drain's grant and to the release of the network afterwards.
TEST_CASE("Cache line port: a one-lane secondary drain costs a full grant",
          "[cache][line_port]") {
    // Returns {cycles from the primary fill to the secondary's drain event,
    //          cycles from the drain event to the next accepted command}.
    auto drain_profile = [](uint32_t secondary_mask) {
        PortFixture f;
        f.install_line(LINE_C, /*warp=*/3);   // a resident line for the probe command

        // Primary load miss on line A (warp 0), then a same-line secondary
        // (warp 1) carrying `secondary_mask`.
        f.evaluate_phase();
        f.gather_file.claim(0, 1, 0, 0, 0);
        f.stage_load(LINE_A, 0, FULL_MASK, make_values(10));
        f.commit_phase();

        f.evaluate_phase();
        REQUIRE(f.cache.next_cmd_ready());
        f.gather_file.claim(1, 2, 0, 0, 0);
        f.stage_load(LINE_A, 1, secondary_mask, make_values(20));
        f.commit_phase();

        f.evaluate_phase();
        REQUIRE(f.cache.next_cmd_ready());
        REQUIRE(f.cache.secondary_mshr_count() == 0);   // still staged
        f.commit_phase();
        REQUIRE(f.cache.secondary_mshr_count() == 1);

        // Run until the primary's fill event is observed.
        uint32_t guard = 0;
        while (!f.cache.current_last_fill_event().valid && guard++ < 64) {
            f.tick();
        }
        REQUIRE(f.cache.current_last_fill_event().valid);
        REQUIRE(f.cache.current_last_fill_event().line_addr == LINE_A);

        // From here on, a store hit to the resident probe line is re-staged
        // every cycle so the network's release is observable.
        uint32_t fill_to_drain = 0;
        uint32_t drain_to_accept = 0;
        bool seen_drain = false;
        for (uint32_t step = 1; step <= 4 * WARP_SIZE; ++step) {
            f.evaluate_phase();
            const bool ready = f.cache.next_cmd_ready();
            f.stage_store(LINE_C, /*warp=*/3);
            f.commit_phase();
            if (!seen_drain && f.cache.current_last_drain_event().valid) {
                seen_drain = true;
                fill_to_drain = step;
            }
            // The drain cycle itself is a candidate accept cycle: a drain that
            // released the network early would let the probe command through on
            // its own grant cycle, for a gap of zero.
            if (seen_drain && ready) {
                drain_to_accept = step - fill_to_drain;
                break;
            }
        }
        REQUIRE(seen_drain);
        return std::make_pair(fill_to_drain, drain_to_accept);
    };

    const auto lone_lane = drain_profile(0x1u);
    const auto full_warp = drain_profile(FULL_MASK);

    // The drain cannot start until the primary's extraction releases the
    // network, and it then holds the network for its own full grant.
    REQUIRE(lone_lane.first == NARROW_BEATS);
    REQUIRE(lone_lane.second == NARROW_BEATS);
    REQUIRE(lone_lane == full_warp);
}

// ─────────────────────────────────────────────────────────────────────────────
// Claim 2 -- back-to-back grants, no bubble.
// ─────────────────────────────────────────────────────────────────────────────

// A stream of same-shape operations sustains exactly one per B cycles. Store
// hits are used as the stream because they need no gather buffer, so the
// spacing measured is the network's and nothing else's. A grant/apply state
// machine that inserted a turnaround cycle between operations would show gaps
// of B+1.
TEST_CASE("Cache line port: a hit stream sustains one operation per B cycles with no bubble",
          "[cache][line_port]") {
    auto accept_gaps = [](uint32_t beat_lanes, uint32_t cycles) {
        PortFixture f(beat_lanes);
        f.install_line(LINE_A, /*warp=*/0);

        std::vector<uint32_t> accepts;
        for (uint32_t step = 0; step < cycles; ++step) {
            f.evaluate_phase();
            if (f.cache.next_cmd_ready()) accepts.push_back(step);
            f.stage_store(LINE_A, /*warp=*/0);
            f.commit_phase();
        }
        return accepts;
    };

    SECTION("narrow network: exactly B cycles between accepts") {
        const auto accepts = accept_gaps(NARROW_LANES, 24);
        REQUIRE(accepts.size() >= 4);
        for (size_t i = 1; i < accepts.size(); ++i) {
            REQUIRE(accepts[i] - accepts[i - 1] == NARROW_BEATS);
        }
    }

    SECTION("one beat per operation: an accept every cycle") {
        const auto accepts = accept_gaps(WIDE_LANES, 24);
        REQUIRE(accepts.size() >= 4);
        for (size_t i = 1; i < accepts.size(); ++i) {
            REQUIRE(accepts[i] - accepts[i - 1] == 1u);
        }
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// Claim 3 -- the architectural effect lands on the final beat.
// ─────────────────────────────────────────────────────────────────────────────

// Gather slots and filled_count become visible atomically on the final beat,
// never earlier. Writeback eligibility therefore moves out by B-1 cycles
// relative to the one-beat network. An implementation that applied at grant
// and merely counted the beats out afterwards would show filled_count == 32 on
// the grant cycle in both arms.
TEST_CASE("Cache line port: gather slots land on the final beat, not the grant beat",
          "[cache][line_port]") {
    // Cycles from the accept of a hit load to the cycle its gather buffer is
    // complete, with the per-cycle slot state checked along the way.
    auto latency_to_result = [](uint32_t beat_lanes) {
        PortFixture f(beat_lanes);
        f.install_line(LINE_A, /*warp=*/0);
        // Observe the completed buffer rather than retiring it. Disabled only
        // after the install, whose own gather result must be consumed for the
        // has-result flag to start from a clean state.
        f.consume_gather = false;
        REQUIRE_FALSE(f.gather_file.current_has_result());

        f.evaluate_phase();
        f.gather_file.claim(/*warp_id=*/1, /*dest_reg=*/3, 0, 0, 0);
        f.stage_load(LINE_A, 1, FULL_MASK, make_values(7000));
        f.commit_phase();

        f.evaluate_phase();
        REQUIRE(f.cache.next_cmd_ready());
        f.commit_phase();

        const uint32_t beats = WARP_SIZE / beat_lanes;
        // Grant cycle counts as beat 1; slots must stay empty until beat B.
        for (uint32_t beat = 1; beat < beats; ++beat) {
            REQUIRE(f.gather_file.buffer(1).filled_count == 0);
            REQUIRE_FALSE(f.gather_file.current_has_result());
            f.tick();
        }
        REQUIRE(f.gather_file.buffer(1).filled_count == WARP_SIZE);
        REQUIRE(f.gather_file.buffer(1).values[0] == 7000);
        REQUIRE(f.gather_file.buffer(1).values[WARP_SIZE - 1] == 7000 + WARP_SIZE - 1);
        // has_result_ is recomputed at the same commit that latches the slots.
        REQUIRE(f.gather_file.current_has_result());
        return beats;
    };

    REQUIRE(latency_to_result(WIDE_LANES) == 1u);
    REQUIRE(latency_to_result(NARROW_LANES) == NARROW_BEATS);
    // The whole cost of the narrow network on a hit's load-to-use path.
    REQUIRE(NARROW_BEATS - 1u == 3u);
}

// The store side of the same rule: the write-buffer entry appears on the final
// beat, so drain eligibility starts there and not at the grant. An
// implementation that pushed at grant would show a depth of 1 three cycles
// early.
TEST_CASE("Cache line port: a store's write-buffer push lands on the final beat",
          "[cache][line_port]") {
    PortFixture f;
    f.install_line(LINE_A, /*warp=*/0);
    REQUIRE(f.cache.write_buffer_size() == 0);

    f.evaluate_phase();
    f.stage_store(LINE_A, /*warp=*/0);
    f.commit_phase();

    f.evaluate_phase();
    REQUIRE(f.cache.next_cmd_ready());
    REQUIRE(f.stats.store_hits == 1);
    const uint64_t writes_before = f.stats.external_memory_writes;
    f.commit_phase();

    // Nothing may enter the write buffer -- or reach memory -- before the
    // final beat.
    for (uint32_t beat = 1; beat < NARROW_BEATS; ++beat) {
        REQUIRE(f.cache.write_buffer_size() == 0);
        REQUIRE(f.stats.external_memory_writes == writes_before);
        f.evaluate_phase();
        f.commit_phase();
    }
    REQUIRE(f.cache.write_buffer_size() == 1);
    // Exactly B beats of occupancy were charged for the one compose.
    REQUIRE(f.stats.line_port_busy_cycles >= NARROW_BEATS);
}

// Write-buffer backpressure begins at the push, which is the final beat. While
// a compose is in flight the buffer is still empty, so a following store is
// held by the network and not by the buffer -- the attribution flips only once
// the entry has actually landed. A push at the grant beat would attribute the
// intervening cycles to WRITE_BUFFER_FULL instead.
TEST_CASE("Cache line port: write-buffer backpressure starts at the push, not the grant",
          "[cache][line_port]") {
    PortFixture f(NARROW_LANES, NUM_MSHRS, /*wb_depth=*/1);
    f.drain_writes = false;   // hold the entry so the buffer stays full
    f.install_line(LINE_A, /*warp=*/0);

    f.evaluate_phase();
    f.stage_store(LINE_A, /*warp=*/0);
    f.commit_phase();

    f.evaluate_phase();
    REQUIRE(f.cache.next_cmd_ready());
    const uint64_t wb_stalls_at_grant = f.stats.write_buffer_stall_cycles;
    f.stage_store(LINE_A, /*warp=*/0);
    f.commit_phase();

    // Beats 2..B: the buffer is still empty, so the refusal is the network's.
    for (uint32_t beat = 1; beat < NARROW_BEATS; ++beat) {
        const uint64_t waits_before = f.stats.line_port_wait_cmd_cycles;
        REQUIRE(f.cache.write_buffer_size() == 0);
        f.evaluate_phase();
        REQUIRE_FALSE(f.cache.next_cmd_ready());
        REQUIRE(f.stats.line_port_wait_cmd_cycles == waits_before + 1);
        REQUIRE(f.stats.write_buffer_stall_cycles == wb_stalls_at_grant);
        REQUIRE(f.cache.next_stall_reason() != CacheStallReason::WRITE_BUFFER_FULL);
        f.stage_store(LINE_A, /*warp=*/0);
        f.commit_phase();
    }

    // The entry has landed; from here the buffer is what refuses.
    REQUIRE(f.cache.write_buffer_size() == 1);
    const uint64_t waits_before = f.stats.line_port_wait_cmd_cycles;
    f.evaluate_phase();
    REQUIRE_FALSE(f.cache.next_cmd_ready());
    REQUIRE(f.cache.next_stall_reason() == CacheStallReason::WRITE_BUFFER_FULL);
    REQUIRE(f.stats.write_buffer_stall_cycles == wb_stalls_at_grant + 1);
    REQUIRE(f.stats.line_port_wait_cmd_cycles == waits_before);
    f.commit_phase();
}

// Spec sec 5.3 *Write miss*: a written-around store miss occupies the shared
// network for the standard store charge -- a compose-only pass, the same cost
// as a store hit, with the array write suppressed. Measured as the gap between
// two accepted store commands, once on a resident line and once on a line the
// cache does not hold at all. A model that skipped the crossing because there
// was nothing to write into would accept the second write-around store on the
// very next cycle.
TEST_CASE("Cache line port: a written-around store miss pays a full store grant",
          "[cache][line_port]") {
    // Returns the number of cycles between two consecutive accepted stores to
    // `line`, with `resident` selecting whether the line was installed first.
    auto store_accept_gap = [](uint32_t line, bool resident) {
        PortFixture f;
        f.drain_writes = false;   // keep the pushes visible as buffer depth
        if (resident) f.install_line(line, /*warp=*/0);

        uint32_t first_accept = 0;
        uint32_t second_accept = 0;
        for (uint32_t step = 1; step <= 4 * WARP_SIZE; ++step) {
            f.evaluate_phase();
            const bool ready = f.cache.next_cmd_ready();
            f.stage_store(line, /*warp=*/0);
            f.commit_phase();
            if (ready) {
                if (first_accept == 0) {
                    first_accept = step;
                } else {
                    second_accept = step;
                    break;
                }
            }
        }
        REQUIRE(second_accept > first_accept);
        // Run out the second store's remaining beats: its entry lands on the
        // final one, so both stores are then in the buffer, one entry each.
        for (uint32_t beat = 1; beat < NARROW_BEATS; ++beat) f.tick();
        REQUIRE(f.cache.write_buffer_size() == 2);
        return second_accept - first_accept;
    };

    const uint32_t hit_gap = store_accept_gap(LINE_A, /*resident=*/true);
    const uint32_t write_around_gap = store_accept_gap(LINE_B, /*resident=*/false);

    REQUIRE(hit_gap == NARROW_BEATS);
    REQUIRE(write_around_gap == hit_gap);
}

// Every lane<->line crossing pays its own grant: a load primary's fill
// extraction is one, and the store secondary draining behind it is another.
// The two therefore land exactly B cycles apart -- the extraction's slots on
// its final beat, the drain's write-buffer entry on the final beat of its own
// grant. A model that charged the fill and the drain to a single crossing
// would complete both in the same cycle.
TEST_CASE("Cache line port: fill extraction and secondary store drain each pay a grant",
          "[cache][line_port]") {
    PortFixture f;
    f.drain_writes = false;   // the buffer depth becomes a cumulative record
    f.consume_gather = false; // keep the fill's writeback observable

    // Load miss on line A opens the chain -- a chain primary is always a load
    // (spec sec 5.3) -- then a same-line store chains onto it as a secondary
    // rather than writing around.
    f.evaluate_phase();
    f.gather_file.claim(/*warp=*/0, /*dest_reg=*/1, 0, 0, 0);
    f.stage_load(LINE_A, /*warp=*/0, FULL_MASK, make_values(10));
    f.commit_phase();
    f.evaluate_phase();
    REQUIRE(f.cache.next_cmd_ready());
    f.stage_store(LINE_A, /*warp=*/1);
    f.commit_phase();
    f.evaluate_phase();
    REQUIRE(f.cache.next_cmd_ready());
    f.commit_phase();
    REQUIRE(f.cache.secondary_mshr_count() == 1);
    REQUIRE(f.stats.mshr_merged_stores == 1);
    REQUIRE(f.stats.write_around_store_misses == 0);

    uint32_t guard = 0;
    while (!f.cache.current_last_fill_event().valid && guard++ < 64) {
        f.tick();
    }
    REQUIRE_FALSE(f.cache.current_last_fill_event().is_store);
    // The fill grants the network at this cycle; neither its extraction nor
    // the secondary's compose has landed yet.
    REQUIRE(f.cache.write_buffer_size() == 0);

    uint32_t extraction_step = 0;
    uint32_t push_step = 0;
    uint32_t drain_step = 0;
    for (uint32_t step = 1; step <= 4 * WARP_SIZE; ++step) {
        f.tick();
        if (extraction_step == 0 && f.gather_file.current_has_result()) {
            extraction_step = step;
        }
        if (drain_step == 0 && f.cache.current_last_drain_event().valid) {
            drain_step = step;
        }
        if (push_step == 0 && f.cache.write_buffer_size() == 1) {
            push_step = step;
            break;
        }
    }

    REQUIRE(extraction_step == NARROW_BEATS - 1);   // the fill's final beat
    REQUIRE(drain_step == NARROW_BEATS);            // the drain grants after it
    REQUIRE(push_step - extraction_step == NARROW_BEATS);  // its own full grant
    REQUIRE(f.cache.pinned_line_count() == 0);      // pin clears with the last entry
}

// ─────────────────────────────────────────────────────────────────────────────
// Claim 4 -- contended-regrant priority FILL > secondary drain > cmd.
// ─────────────────────────────────────────────────────────────────────────────

// Three requesters contend for the same regrant: a fill deferred while the
// network was busy, a secondary chain head waiting to drain, and a staged
// store-hit command. The fill takes the network; the drain takes the next
// grant; the command takes the one after that. All three pairwise orderings
// are exercised in one run.
//
// A single-requester test would pass against any arbitration order, so the
// scenario forces all three to be simultaneously eligible on the regrant
// cycle and asserts the two losers' wait counters advance on that same cycle.
// Distinct from the mixed-beat-count contention cases further down: here the
// contended regrant is created by a fill EXTRACTION releasing the network
// (one secondary, uniform charges), there by a long secondary DRAIN (a
// two-secondary chain, per-contender charges). The two release points
// exercise different grant sites and both must hold the order.
TEST_CASE("Cache line port: contended regrant goes FILL > secondary drain > cmd",
          "[cache][line_port]") {
    PortFixture f;
    f.install_line(LINE_C, /*warp=*/3);   // resident line for the probe store

    // Primary miss on line A (warp 0).
    f.evaluate_phase();
    f.gather_file.claim(0, 1, 0, 0, 0);
    f.stage_load(LINE_A, 0, FULL_MASK, make_values(10));
    f.commit_phase();

    // Same-line secondary (warp 1) -- becomes the chain head once the primary
    // fills.
    f.evaluate_phase();
    REQUIRE(f.cache.next_cmd_ready());
    f.gather_file.claim(1, 2, 0, 0, 0);
    f.stage_load(LINE_A, 1, FULL_MASK, make_values(20));
    f.commit_phase();

    // Primary miss on line B (warp 2) two cycles behind A, so its response
    // arrives while A's extraction still owns the network.
    f.evaluate_phase();
    REQUIRE(f.cache.next_cmd_ready());
    f.gather_file.claim(2, 3, 0, 0, 0);
    f.stage_load(LINE_B, 2, FULL_MASK, make_values(30));
    f.commit_phase();

    f.evaluate_phase();
    REQUIRE(f.cache.next_cmd_ready());
    f.commit_phase();

    // Run with no command staged until line A's fill event is seen, so the
    // probe store cannot perturb the setup.
    uint32_t guard = 0;
    while (!f.cache.current_last_fill_event().valid && guard++ < 64) {
        f.tick();
    }
    REQUIRE(f.cache.current_last_fill_event().line_addr == LINE_A);

    // From the cycle after A's fill, re-stage a store hit to line C every
    // cycle (the coalescer's hold-and-retry) and record every cycle boundary.
    std::vector<CycleObservation> log;
    for (uint32_t step = 0; step < 4 * WARP_SIZE; ++step) {
        f.evaluate_phase();
        f.stage_store(LINE_C, /*warp=*/3);
        f.commit_phase();
        log.push_back(f.observe());
    }

    // Locate the three grants.
    size_t idx_fill_b = log.size();
    size_t idx_drain = log.size();
    size_t idx_cmd = log.size();
    for (size_t i = 0; i < log.size(); ++i) {
        if (idx_fill_b == log.size() && log[i].fill_event && log[i].fill_line == LINE_B) {
            idx_fill_b = i;
        }
        if (idx_drain == log.size() && log[i].drain_event) idx_drain = i;
        if (idx_cmd == log.size() && log[i].cmd_ready) idx_cmd = i;
    }
    REQUIRE(idx_fill_b < log.size());
    REQUIRE(idx_drain < log.size());
    REQUIRE(idx_cmd < log.size());

    // The fill really was held off by the busy network before it won -- a fill
    // never preempts an operation already in flight.
    REQUIRE(log[idx_fill_b].wait_fill > 0);

    // FILL beats both other requesters on the contended cycle: on the cycle
    // the fill lands, the drain and the command each register one more
    // network-busy wait and neither makes progress.
    REQUIRE(idx_fill_b > 0);
    REQUIRE(log[idx_fill_b].wait_drain == log[idx_fill_b - 1].wait_drain + 1);
    REQUIRE(log[idx_fill_b].wait_cmd == log[idx_fill_b - 1].wait_cmd + 1);
    REQUIRE(log[idx_fill_b].secondary_drains == 0);
    REQUIRE_FALSE(log[idx_fill_b].cmd_ready);

    // The drain takes the next grant, exactly B cycles later, and the command
    // still loses on that cycle.
    REQUIRE(idx_drain == idx_fill_b + NARROW_BEATS);
    REQUIRE(log[idx_drain].drain_warp == 1u);
    REQUIRE(log[idx_drain].secondary_drains == 1);
    REQUIRE_FALSE(log[idx_drain].cmd_ready);
    REQUIRE(log[idx_drain].wait_cmd == log[idx_drain - 1].wait_cmd + 1);

    // The command finally wins the grant after the drain's beats retire.
    REQUIRE(idx_cmd == idx_drain + NARROW_BEATS);
}

// Stall-reason precedence: PORT_BUSY is the shallowest classification and must
// never mask a queue-exhaustion or residency cause. A chain-pinned line and a
// busy network coexist for the whole of a fill's occupancy; the deeper reason
// must be the one reported.
TEST_CASE("Cache line port: PORT_BUSY never masks a deeper stall reason",
          "[cache][line_port]") {
    SECTION("MSHR_FULL outranks PORT_BUSY") {
        // One MSHR only, so a single outstanding miss exhausts the file while
        // an unrelated hit extraction owns the network.
        PortFixture f(NARROW_LANES, /*num_mshrs=*/1);
        f.install_line(LINE_A, /*warp=*/0);

        f.evaluate_phase();
        f.gather_file.claim(/*warp_id=*/1, /*dest_reg=*/3, 0, 0, 0);
        f.stage_load(LINE_A, 1, FULL_MASK, make_values(1000));
        f.commit_phase();

        // Grant the network to the hit extraction.
        f.evaluate_phase();
        REQUIRE(f.cache.next_cmd_ready());
        // A miss crosses no lane/line boundary at accept time, so it is
        // admitted while the network is busy and takes the only MSHR.
        f.stage_load(LINE_B, /*warp=*/2, FULL_MASK, make_values(2000));
        f.commit_phase();

        f.evaluate_phase();
        REQUIRE(f.cache.next_cmd_ready());
        REQUIRE(f.stats.load_misses >= 1);
        f.commit_phase();

        // Network still owes beats and the MSHR file is exhausted.
        REQUIRE(f.cache.next_cmd_stall_reason() == CacheStallReason::MSHR_FULL);
    }

    SECTION("LINE_PINNED outranks PORT_BUSY") {
        PortFixture f;
        // Primary + secondary on line A: the fill pins the line for the whole
        // of its own extraction and the drain that follows.
        f.evaluate_phase();
        f.gather_file.claim(0, 1, 0, 0, 0);
        f.stage_load(LINE_A, 0, FULL_MASK, make_values(10));
        f.commit_phase();

        f.evaluate_phase();
        REQUIRE(f.cache.next_cmd_ready());
        f.gather_file.claim(1, 2, 0, 0, 0);
        f.stage_load(LINE_A, 1, FULL_MASK, make_values(20));
        f.commit_phase();

        f.evaluate_phase();
        REQUIRE(f.cache.next_cmd_ready());
        f.commit_phase();

        uint32_t guard = 0;
        while (!f.cache.current_last_fill_event().valid && guard++ < 64) {
            f.tick();
        }
        REQUIRE(f.cache.pinned_line_count() == 1);
        // Mid-occupancy: both the pin and the beat countdown are live.
        f.tick();
        REQUIRE(f.cache.pinned_line_count() == 1);
        REQUIRE(f.cache.next_cmd_stall_reason() == CacheStallReason::LINE_PINNED);
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// Claim 5 -- producer-side backpressure while the network is busy.
// ─────────────────────────────────────────────────────────────────────────────

// The coalescer's residual mask must advance only on an accepted command. With
// a two-line load against resident lines, the network admits one line request
// per B cycles; on the intervening cycles the residual is frozen and the
// coalescer stays busy. If the residual advanced on a refused command, the
// second line's lanes would clear without ever being serviced and the load
// would retire with half its slots unfilled.
TEST_CASE("Coalescing: residual mask freezes while the lane<->line network is busy",
          "[coalescing][line_port]") {
    CoalPortFixture f(NARROW_LANES);
    const auto addrs = two_line_addresses();

    // First pass installs both lines.
    f.ldst.accept(make_load_dispatch(0, /*dest_reg=*/5, addrs), 1);
    f.settle_ldst();
    for (uint32_t i = 0; i < 8 * MEM_LATENCY + 8 * WARP_SIZE; ++i) {
        f.tick();
    }
    REQUIRE(f.coal.is_idle());
    REQUIRE(f.cache.is_idle());
    const uint64_t waits_before = f.stats.line_port_wait_cmd_cycles;

    // Second pass: both lines hit, so every line request is a lane<->line
    // grant and the cadence is the network's alone.
    f.ldst.accept(make_load_dispatch(0, /*dest_reg=*/6, addrs), 100);
    f.settle_ldst();

    std::vector<uint32_t> accept_cycles;
    std::vector<uint32_t> residual_after;
    uint32_t previous_residual = 0;
    bool residual_moved_without_accept = false;
    for (uint32_t step = 0; step < 6 * NARROW_BEATS; ++step) {
        f.tick();
        const bool ready = f.cache.next_cmd_ready();
        const uint32_t residual = f.coal.residual_mask();
        if (ready) accept_cycles.push_back(step);
        // The residual may only shrink on a cycle the cache accepted, or grow
        // on the cycle a fresh FIFO entry is popped (residual seeded from the
        // active mask).
        if (!ready && residual < previous_residual) residual_moved_without_accept = true;
        previous_residual = residual;
        residual_after.push_back(residual);
    }

    REQUIRE_FALSE(residual_moved_without_accept);
    REQUIRE(accept_cycles.size() == 2);
    REQUIRE(accept_cycles[1] - accept_cycles[0] == NARROW_BEATS);
    // The refusals were the network's, not a queue's.
    REQUIRE(f.stats.line_port_wait_cmd_cycles >= waits_before + (NARROW_BEATS - 1));
    // Between the two accepts the residual held exactly the un-serviced half.
    for (uint32_t step = accept_cycles[0]; step < accept_cycles[1]; ++step) {
        REQUIRE(residual_after[step] == residual_after[accept_cycles[0]]);
        REQUIRE(residual_after[step] != 0u);
    }
    // Both halves eventually landed -- the freeze was backpressure, not loss.
    for (uint32_t i = 0; i < 4 * WARP_SIZE; ++i) f.tick();
    REQUIRE(f.coal.residual_mask() == 0u);
    REQUIRE(f.coal.is_idle());
}

// ─────────────────────────────────────────────────────────────────────────────
// Claim 7 -- deferred fills.
// ─────────────────────────────────────────────────────────────────────────────

// A fill that finds the network busy is held in the deferred-fill carrier and
// retried every cycle, and no further memory response is consumed while it
// waits. A deferral that dropped the response, or that kept draining the
// response FIFO underneath, would reorder or lose a fill.
TEST_CASE("Cache line port: a port-busy fill defers, retries, and consumes no new response",
          "[cache][line_port]") {
    PortFixture f;

    // Three primary misses to distinct sets on consecutive cycles; their
    // responses return in the same order.
    const uint32_t lines[3] = {LINE_A, LINE_B, LINE_C};
    for (uint32_t i = 0; i < 3; ++i) {
        f.evaluate_phase();
        f.gather_file.claim(i, static_cast<uint8_t>(i + 1), 0, 0, 0);
        f.stage_load(lines[i], i, FULL_MASK, make_values(100 * (i + 1)));
        f.commit_phase();
        f.evaluate_phase();
        REQUIRE(f.cache.next_cmd_ready());
        f.commit_phase();
    }

    std::vector<uint32_t> fill_order;
    std::vector<uint32_t> fill_steps;
    bool saw_backed_up_response_while_deferred = false;
    uint32_t deferred_mshr = 0;
    bool deferred_mshr_latched = false;
    bool deferred_mshr_changed = false;

    for (uint32_t step = 0; step < 8 * WARP_SIZE; ++step) {
        f.tick();
        if (f.cache.current_last_fill_event().valid) {
            fill_order.push_back(f.cache.current_last_fill_event().line_addr);
            fill_steps.push_back(step);
        }
        const auto& pending = f.cache.current_pending_fill();
        if (pending.valid) {
            // A held fill must keep its identity across every retry cycle.
            if (!deferred_mshr_latched) {
                deferred_mshr = pending.response.mshr_id;
                deferred_mshr_latched = true;
            } else if (pending.response.mshr_id != deferred_mshr) {
                deferred_mshr_changed = true;
            }
            // The response behind the held one stays queued.
            if (f.mem_responses.current_size() > 0) {
                saw_backed_up_response_while_deferred = true;
            }
        } else {
            deferred_mshr_latched = false;
        }
        if (fill_order.size() == 3) break;
    }

    REQUIRE(fill_order.size() == 3);
    // Fills land in response order, one per full grant.
    REQUIRE(fill_order[0] == LINE_A);
    REQUIRE(fill_order[1] == LINE_B);
    REQUIRE(fill_order[2] == LINE_C);
    REQUIRE_FALSE(deferred_mshr_changed);
    REQUIRE(saw_backed_up_response_while_deferred);
    // Each fill takes a full grant, so back-to-back fills land exactly B
    // cycles apart -- responses arriving faster than that are queued, never
    // merged into a shorter crossing.
    REQUIRE(fill_steps[1] - fill_steps[0] == NARROW_BEATS);
    REQUIRE(fill_steps[2] - fill_steps[1] == NARROW_BEATS);
    // The deferrals were charged per waiting cycle, not once per fill.
    REQUIRE(f.stats.line_port_wait_fill_cycles > 2);
}

// A chain of secondaries drains in allocation order at one entry per B cycles,
// and the pin clears with the last entry. Draining two entries in one grant,
// or out of order, would break the §5.3.1 chain contract.
TEST_CASE("Cache line port: a secondary chain drains in order, one entry per grant",
          "[cache][line_port]") {
    PortFixture f;

    // Primary (warp 0) plus two secondaries (warps 1, 2) on line A.
    for (uint32_t i = 0; i < 3; ++i) {
        f.evaluate_phase();
        f.gather_file.claim(i, static_cast<uint8_t>(i + 1), 0, 0, 0);
        f.stage_load(LINE_A, i, FULL_MASK, make_values(100 * (i + 1)));
        f.commit_phase();
        f.evaluate_phase();
        REQUIRE(f.cache.next_cmd_ready());
        f.commit_phase();
    }
    f.commit_phase();
    REQUIRE(f.cache.secondary_mshr_count() == 2);

    uint32_t guard = 0;
    while (!f.cache.current_last_fill_event().valid && guard++ < 64) {
        f.tick();
    }
    const uint32_t fill_step = guard;

    std::vector<std::pair<uint32_t, uint32_t>> drains;   // (cycle offset, warp)
    for (uint32_t step = 1; step <= 4 * WARP_SIZE; ++step) {
        f.tick();
        if (f.cache.current_last_drain_event().valid) {
            drains.emplace_back(step, f.cache.current_last_drain_event().warp_id);
        }
        if (drains.size() == 2) break;
    }
    (void)fill_step;

    REQUIRE(drains.size() == 2);
    REQUIRE(drains[0].second == 1u);          // allocation order
    REQUIRE(drains[1].second == 2u);
    REQUIRE(drains[0].first == NARROW_BEATS); // after the fill's own grant
    REQUIRE(drains[1].first - drains[0].first == NARROW_BEATS);
    // The pin survives until the last secondary retires.
    REQUIRE(f.cache.pinned_line_count() == 0);
}

// ─────────────────────────────────────────────────────────────────────────────
// One beat per operation -- the degenerate configuration.
// ─────────────────────────────────────────────────────────────────────────────

// At one beat per operation the network is not an exclusive resource: the
// gather and scatter directions each complete the cycle they are granted, so a
// load fill and a store compose still coincide in one cycle, and PORT_BUSY is
// unreachable. Widening the exclusivity to the default would be a silent
// timing regression on every existing workload.
TEST_CASE("Cache line port: one beat per operation keeps fill and store compose concurrent",
          "[cache][line_port]") {
    // Runs a load fill for line A while re-staging a store hit to line C, and
    // reports whether the store was accepted on the fill's own cycle.
    auto fill_cycle_store_accepted = [](uint32_t beat_lanes) {
        PortFixture f(beat_lanes);
        f.install_line(LINE_C, /*warp=*/3);

        f.evaluate_phase();
        f.gather_file.claim(0, 1, 0, 0, 0);
        f.stage_load(LINE_A, 0, FULL_MASK, make_values(500));
        f.commit_phase();

        f.evaluate_phase();
        REQUIRE(f.cache.next_cmd_ready());
        f.stage_store(LINE_C, /*warp=*/3);
        f.commit_phase();

        bool accepted_on_fill_cycle = false;
        bool saw_fill = false;
        for (uint32_t step = 0; step < 4 * WARP_SIZE && !saw_fill; ++step) {
            f.evaluate_phase();
            const bool ready = f.cache.next_cmd_ready();
            f.stage_store(LINE_C, /*warp=*/3);
            f.commit_phase();
            if (f.cache.current_last_fill_event().valid &&
                f.cache.current_last_fill_event().line_addr == LINE_A) {
                saw_fill = true;
                accepted_on_fill_cycle = ready;
            }
        }
        REQUIRE(saw_fill);
        return accepted_on_fill_cycle;
    };

    REQUIRE(fill_cycle_store_accepted(WIDE_LANES));
    // The same pairing is exclusive once the network is genuinely shared.
    REQUIRE_FALSE(fill_cycle_store_accepted(NARROW_LANES));
}

// PORT_BUSY is structurally unreachable at one beat per operation, and none of
// the three wait counters can move. This is the degenerate-config anchor: any
// future change that lets the beat countdown arm at the default would trip it.
TEST_CASE("Cache line port: one beat per operation never reports PORT_BUSY",
          "[cache][line_port]") {
    PortFixture f(WIDE_LANES);
    f.install_line(LINE_A, /*warp=*/0);
    f.install_line(LINE_B, /*warp=*/1);

    // A mixed stream: store hits, load hits, and a miss, with the stall reason
    // sampled at every cycle boundary.
    for (uint32_t step = 0; step < 6 * WARP_SIZE; ++step) {
        f.evaluate_phase();
        if (step % 4 == 0) {
            f.stage_store(LINE_A, /*warp=*/0);
        } else if (step % 4 == 2 && !f.gather_file.buffer(2).busy) {
            f.gather_file.claim(2, /*dest_reg=*/6, 0, 0, 0);
            f.stage_load(LINE_B, 2, FULL_MASK, make_values(step));
        }
        f.commit_phase();
        REQUIRE(f.cache.next_cmd_stall_reason() != CacheStallReason::PORT_BUSY);
    }

    REQUIRE(f.stats.line_port_wait_fill_cycles == 0);
    REQUIRE(f.stats.line_port_wait_drain_cycles == 0);
    REQUIRE(f.stats.line_port_wait_cmd_cycles == 0);
    // At one beat per operation the busy counter counts operations, and the
    // network is never occupied at a cycle boundary.
    REQUIRE(f.stats.line_port_busy_cycles > 0);
    REQUIRE(f.cache.next_cmd_stall_reason() != CacheStallReason::PORT_BUSY);
}

// The busy counter is beats, not operations, once the network is narrow: one
// hit extraction charges exactly B, and nothing charges on an idle cycle.
TEST_CASE("Cache line port: line_port_busy_cycles charges exactly B beats per operation",
          "[cache][line_port]") {
    PortFixture f;
    f.install_line(LINE_A, /*warp=*/0);

    const uint64_t idle_baseline = f.stats.line_port_busy_cycles;
    for (uint32_t i = 0; i < 8; ++i) f.tick();
    REQUIRE(f.stats.line_port_busy_cycles == idle_baseline);   // idle cycles are free

    f.evaluate_phase();
    f.gather_file.claim(/*warp_id=*/1, /*dest_reg=*/3, 0, 0, 0);
    f.stage_load(LINE_A, 1, FULL_MASK, make_values(4242));
    f.commit_phase();

    f.evaluate_phase();
    REQUIRE(f.cache.next_cmd_ready());
    f.commit_phase();
    for (uint32_t beat = 1; beat < NARROW_BEATS; ++beat) {
        // An operation still owing beats is live work whose effect has not
        // landed: reporting the cache idle here would let a run terminate with
        // an extraction in flight.
        REQUIRE_FALSE(f.cache.is_idle());
        f.tick();
    }
    REQUIRE(f.stats.line_port_busy_cycles == idle_baseline + NARROW_BEATS);
    REQUIRE(f.cache.is_idle());

    // The network goes idle again and stops charging.
    for (uint32_t i = 0; i < 8; ++i) f.tick();
    REQUIRE(f.stats.line_port_busy_cycles == idle_baseline + NARROW_BEATS);
}

// ─────────────────────────────────────────────────────────────────────────────
// Observability surface.
// ─────────────────────────────────────────────────────────────────────────────

namespace {

std::string slurp(const std::string& path) {
    std::ifstream in(path);
    std::ostringstream out;
    out << in.rdbuf();
    return out.str();
}

struct LinePortArmResult {
    bool saw_line_port_rest = false;
    uint64_t busy = 0;
    uint64_t wait_fill = 0;
    uint64_t wait_drain = 0;
    uint64_t wait_cmd = 0;
    std::string trace;
};

// Run a short warp-parallel load stream end to end at `beat_lanes` and report
// what the observability surface saw.
LinePortArmResult run_line_port_arm(uint32_t beat_lanes, const std::string& trace_path) {
    SimConfig config;
    config.num_warps = 4;
    config.start_pc = 0;
    config.instruction_buffer_depth = 2;
    config.external_memory_latency_cycles = 10;
    config.line_port_beat_lanes = beat_lanes;
    // The banked port is definitionally an 8-lane single-quarter datapath —
    // SimConfig::validate() rejects it at any other beat width — so the
    // degenerate one-beat anchor is only defined against the unconditional
    // whole-line port. Leaving the banked default in place at 32 lanes/beat
    // would stage packings of up to 16 beats onto a network whose floor is
    // one beat, and the anchor's "PORT_BUSY is unreachable" premise would be
    // measuring a configuration the machine cannot be built in.
    config.l1_banked_line_port = (beat_lanes == 8);
    config.kernel_args[0] = 0x1000;

    FunctionalModel model(config);
    for (uint32_t i = 0; i < 8; ++i) {
        model.memory().write32(0x1000 + 4 * i, 0xA0 + i);
    }
    // Six uniform loads per warp, all aliasing one 128-byte line: after the
    // first miss every request is a hit extraction, so the only thing that can
    // hold a warp back at the cache is the lane<->line network.
    const std::vector<uint32_t> program = {
        LW(5, 1, 0), LW(6, 1, 4),  LW(7, 1, 8),
        LW(8, 1, 12), LW(9, 1, 16), LW(10, 1, 20),
        ECALL()
    };
    for (size_t i = 0; i < program.size(); ++i) {
        model.instruction_memory().write(static_cast<uint32_t>(i), program[i]);
    }
    model.init_kernel(config);

    std::remove(trace_path.c_str());
    LinePortArmResult result;
    Stats stats;
    TimingTraceOptions trace_options;
    trace_options.output_path = trace_path;
    {
        TimingModel timing(config, model, stats, trace_options);
        for (uint32_t i = 0; i < 4000 && timing.tick(); ++i) {
            const auto& snapshot = timing.current_cycle_snapshot();
            if (!snapshot.has_value()) continue;
            for (uint32_t w = 0; w < config.num_warps; ++w) {
                if (snapshot->warps[w].state == WarpTraceState::AT_REST &&
                    snapshot->warps[w].rest_reason == WarpRestReason::WAIT_L1_LINE_PORT) {
                    result.saw_line_port_rest = true;
                }
            }
        }
    }
    result.busy = stats.line_port_busy_cycles;
    result.wait_fill = stats.line_port_wait_fill_cycles;
    result.wait_drain = stats.line_port_wait_drain_cycles;
    result.wait_cmd = stats.line_port_wait_cmd_cycles;
    result.trace = slurp(trace_path);
    std::remove(trace_path.c_str());
    return result;
}

} // namespace

// The PORT_BUSY classification has to survive the whole chain: cache stall
// reason -> WarpRestReason -> the rendered slice name in the emitted trace, and
// the coalescer slice's stall_reason argument. A counter that moved without the
// trace surface following it would leave an operator unable to attribute the
// stall.
TEST_CASE("Cache line port: a busy network surfaces as WAIT_L1_LINE_PORT end to end",
          "[integration][line_port]") {
    const auto narrow = run_line_port_arm(NARROW_LANES, "/tmp/gpu_line_port_trace_narrow.json");
    const auto wide = run_line_port_arm(WIDE_LANES, "/tmp/gpu_line_port_trace_wide.json");

    // Narrow network: commands are refused for network occupancy, the warp is
    // classified accordingly, and both renderings appear in the trace.
    REQUIRE(narrow.wait_cmd > 0);
    REQUIRE(narrow.busy > 0);
    REQUIRE(narrow.saw_line_port_rest);
    REQUIRE_FALSE(narrow.trace.empty());
    REQUIRE(narrow.trace.find("wait_l1_line_port") != std::string::npos);
    REQUIRE(narrow.trace.find("line_port_busy") != std::string::npos);

    // One beat per operation: the classification is structurally unreachable
    // and none of the wait counters can move.
    REQUIRE(wide.wait_cmd == 0);
    REQUIRE(wide.wait_fill == 0);
    REQUIRE(wide.wait_drain == 0);
    REQUIRE_FALSE(wide.saw_line_port_rest);
    REQUIRE(wide.trace.find("wait_l1_line_port") == std::string::npos);
    // The busy counter still counts the operations themselves.
    REQUIRE(wide.busy > 0);
}

// ─────────────────────────────────────────────────────────────────────────────
// Banked lane<->line charge (SimConfig::l1_banked_line_port).
// ─────────────────────────────────────────────────────────────────────────────
// Under the banked charge an operation's beat count is
// max(WARP_SIZE / line_port_beat_lanes, its own bank-group packing): the
// unconditional whole-warp crossing is the FLOOR — a sub-floor packing never
// finishes early — and bad packing (sum over banks of ceil(lanes_in_bank/8)
// above the floor) adds beats. The packing rides the command as
// `port_beat_cost` (0 = unbanked staging value). The cases below pin the
// charge plumbing — the packing arithmetic itself is pinned in
// test_l1_bank_cost.cpp.

// A fragmented command occupies exactly its packing when it exceeds the
// floor; a sub-floor packing charges exactly the unconditional beats. A cache
// that charged the raw packing verbatim would show 1-cycle spacing in the
// sub-floor arm; one that ignored the carried cost would show 4-cycle spacing
// in the fragmented arm.
TEST_CASE("Cache line port: a banked command charges its packing floored at the unconditional beats",
          "[cache][line_port][banked]") {
    auto accept_gaps = [](uint8_t cost, uint32_t cycles) {
        PortFixture f;   // 8 lanes per beat
        f.install_line(LINE_A, /*warp=*/0);
        std::vector<uint32_t> accepts;
        for (uint32_t step = 0; step < cycles; ++step) {
            f.evaluate_phase();
            if (f.cache.next_cmd_ready()) accepts.push_back(step);
            f.stage_store(LINE_A, /*warp=*/0, cost);
            f.commit_phase();
        }
        return accepts;
    };

    SECTION("a sub-floor packing charges the unconditional four beats") {
        const auto accepts = accept_gaps(/*cost=*/1, 24);
        REQUIRE(accepts.size() >= 4);
        for (size_t i = 1; i < accepts.size(); ++i) {
            REQUIRE(accepts[i] - accepts[i - 1] == NARROW_BEATS);
        }
    }
    SECTION("a 7-beat fragmented packing charges every beat") {
        const auto accepts = accept_gaps(/*cost=*/7, 30);
        REQUIRE(accepts.size() >= 3);
        for (size_t i = 1; i < accepts.size(); ++i) {
            REQUIRE(accepts[i] - accepts[i - 1] == 7u);
        }
    }
    SECTION("cost 0 charges the unconditional default") {
        const auto accepts = accept_gaps(/*cost=*/0, 24);
        REQUIRE(accepts.size() >= 4);
        for (size_t i = 1; i < accepts.size(); ++i) {
            REQUIRE(accepts[i] - accepts[i - 1] == NARROW_BEATS);
        }
    }
}

// A fill installs the whole line and keeps the fixed whole-line charge no
// matter how the primary's lane group packed, while the same line's SECONDARY
// drain charges the (floored) packing captured at its allocation. Measured
// with the drain_profile shape from the unconditional one-lane-drain case:
// the primary carries a sub-floor packing (charged as the 4-beat floor at the
// fill regardless), and the fragmented secondary's drain occupies its own
// 5-beat packing — longer than any unconditional grant.
TEST_CASE("Cache line port: banked fills stay whole-line while secondary drains pay their captured packing",
          "[cache][line_port][banked]") {
    PortFixture f;
    f.install_line(LINE_C, /*warp=*/3);   // resident probe line

    // One-lane primary miss (packing 1 -> floored fill charge), then a
    // same-line secondary carrying a fragmented packing of 5, staged while
    // the primary is in flight.
    f.evaluate_phase();
    f.gather_file.claim(0, 1, 0, 0, 0);
    f.stage_load(LINE_A, 0, 0x1u, make_values(10), /*port_beat_cost=*/1);
    f.commit_phase();

    f.evaluate_phase();
    REQUIRE(f.cache.next_cmd_ready());
    f.gather_file.claim(1, 2, 0, 0, 0);
    f.stage_load(LINE_A, 1, 0xFFFu, make_values(20), /*port_beat_cost=*/5);
    f.commit_phase();

    f.evaluate_phase();
    REQUIRE(f.cache.next_cmd_ready());
    f.commit_phase();
    REQUIRE(f.cache.secondary_mshr_count() == 1);

    uint32_t guard = 0;
    while (!f.cache.current_last_fill_event().valid && guard++ < 64) {
        f.tick();
    }
    REQUIRE(f.cache.current_last_fill_event().valid);
    REQUIRE(f.cache.current_last_fill_event().line_addr == LINE_A);

    // Probe with store hits so the network's release is observable.
    uint32_t fill_to_drain = 0;
    uint32_t drain_to_accept = 0;
    bool seen_drain = false;
    for (uint32_t step = 1; step <= 4 * WARP_SIZE; ++step) {
        f.evaluate_phase();
        const bool ready = f.cache.next_cmd_ready();
        f.stage_store(LINE_C, /*warp=*/3);
        f.commit_phase();
        if (!seen_drain && f.cache.current_last_drain_event().valid) {
            seen_drain = true;
            fill_to_drain = step;
        }
        if (seen_drain && ready) {
            drain_to_accept = step - fill_to_drain;
            break;
        }
    }
    REQUIRE(seen_drain);
    // The fill's extraction holds the network for the whole-line charge even
    // though the primary's packing was sub-floor...
    REQUIRE(fill_to_drain == NARROW_BEATS);
    // ...and the fragmented secondary's own drain then holds it for its
    // captured 5-beat packing — one beat past the unconditional grant.
    REQUIRE(drain_to_accept == 5);
}

// End-to-end through the coalescer: the staged charge is the configured
// mapping's packing of the elected lane group, floored at the unconditional
// beats. A full-warp access spread 9/9/9/5 over the four 32-byte quarters
// fragments to 7 beats under QUARTER, while the same addresses (all word
// indices 0 mod 8) concentrate into one INTERLEAVED bank and charge the
// 4-beat floor — measured as the total network occupancy of the hit
// extraction.
TEST_CASE("Coalescer stages the configured mapping's bank-group cost",
          "[coalescing][line_port][banked]") {
    auto occupancy_after_accept = [](L1BankMap map) {
        CoalPortFixture f(NARROW_LANES, /*banked_line_port=*/true, map);

        // Warm the line so the measured access is a pure hit extraction.
        std::array<uint32_t, WARP_SIZE> warm{};
        for (uint32_t i = 0; i < WARP_SIZE; ++i) warm[i] = (i % 8) * 4;
        f.ldst.accept(make_load_dispatch(0, 1, warm), /*cycle=*/1);
        f.settle_ldst();
        for (uint32_t i = 0; i < 4 * MEM_LATENCY + 4 * WARP_SIZE; ++i) f.tick();
        REQUIRE(f.cache.is_idle());

        // Quarter populations 9/9/9/5 (packing 2+2+2+1 = 7); the same word
        // indices are all 0 mod 8, so every lane lands in interleaved bank 0
        // (packing ceil(32/8) = 4, exactly the floor).
        std::array<uint32_t, WARP_SIZE> addrs{};
        for (uint32_t i = 0; i < 9; ++i)  addrs[i]      = 0;
        for (uint32_t i = 0; i < 9; ++i)  addrs[9 + i]  = 32;
        for (uint32_t i = 0; i < 9; ++i)  addrs[18 + i] = 64;
        for (uint32_t i = 0; i < 5; ++i)  addrs[27 + i] = 96;
        f.ldst.accept(make_load_dispatch(1, 2, addrs), /*cycle=*/1);
        f.settle_ldst();

        const uint64_t busy_before = f.stats.line_port_busy_cycles;
        uint32_t guard = 0;
        while (f.stats.line_port_busy_cycles == busy_before && guard++ < 64) {
            f.tick();
        }
        // Run to quiescence and report the total network occupancy the
        // access charged.
        for (uint32_t i = 0; i < 16; ++i) f.tick();
        return f.stats.line_port_busy_cycles - busy_before;
    };

    REQUIRE(occupancy_after_accept(L1BankMap::QUARTER) == 7);
    REQUIRE(occupancy_after_accept(L1BankMap::INTERLEAVED) == 4);
}

// The would-cost counters are observation, not charge: they record under BOTH
// mappings on every accepted line request, whether or not the banked charge
// is enabled, and a held command that re-stages for several cycles still
// records exactly once.
TEST_CASE("Banked would-cost counters record once per accepted line request in every mode",
          "[coalescing][line_port][banked]") {
    struct WouldCostSample {
        uint64_t quarter = 0;
        uint64_t interleaved = 0;
        uint64_t quarter_cost2 = 0;
        uint64_t interleaved_cost4 = 0;
        uint64_t quarter_total = 0;
        uint64_t interleaved_total = 0;
    };
    auto run_two_line_access = [](bool banked) {
        CoalPortFixture f(NARROW_LANES, banked, L1BankMap::QUARTER);
        // Lanes 0..15 -> line 0 words 0..15 (two quarters), lanes 16..31 ->
        // line 1 words 0..15: two line requests, each costing 2 under
        // QUARTER and 4 under INTERLEAVED (4 lanes per bank).
        std::array<uint32_t, WARP_SIZE> addrs{};
        for (uint32_t i = 0; i < WARP_SIZE; ++i) {
            addrs[i] = (i < 16) ? i * 4 : LINE_SIZE + (i - 16) * 4;
        }
        f.ldst.accept(make_load_dispatch(0, 1, addrs), /*cycle=*/1);
        f.settle_ldst();
        for (uint32_t i = 0; i < 6 * MEM_LATENCY + 6 * WARP_SIZE; ++i) f.tick();
        REQUIRE(f.cache.is_idle());
        WouldCostSample sample;
        sample.quarter = f.stats.l1_bank_beats_quarter;
        sample.interleaved = f.stats.l1_bank_beats_interleaved;
        sample.quarter_cost2 = f.stats.l1_bank_beats_histogram_quarter[1];
        sample.interleaved_cost4 = f.stats.l1_bank_beats_histogram_interleaved[3];
        for (uint64_t c : f.stats.l1_bank_beats_histogram_quarter) {
            sample.quarter_total += c;
        }
        for (uint64_t c : f.stats.l1_bank_beats_histogram_interleaved) {
            sample.interleaved_total += c;
        }
        return sample;
    };

    for (bool banked : {false, true}) {
        const auto sample = run_two_line_access(banked);
        INFO("banked = " << banked);
        // Two accepted line requests, each recorded exactly once under both
        // mappings.
        REQUIRE(sample.quarter == 4);           // 2 + 2
        REQUIRE(sample.interleaved == 8);       // 4 + 4
        REQUIRE(sample.quarter_cost2 == 2);     // cost 2, twice
        REQUIRE(sample.interleaved_cost4 == 2); // cost 4, twice
        REQUIRE(sample.quarter_total == 2);
        REQUIRE(sample.interleaved_total == 2);
    }
}

// End-to-end through the coalescer under the PHASED packing scheme: the same
// 8-lane 16-byte-stride hit charges 7 beats under quarter (phase 0 spans all
// four banks + three empty-phase beats) but only the floor 4 under the
// DYNAMIC scheme (one beat per bank, packed, then floored) — the delta is
// exactly what the repacking hardware buys on this pattern.
TEST_CASE("Coalescer stages the phased fixed-lane-order cost when configured",
          "[coalescing][line_port][banked][phased]") {
    auto occupancy_after_accept = [](L1BankPacking packing) {
        CoalPortFixture f(NARROW_LANES, /*banked_line_port=*/true,
                          L1BankMap::QUARTER, packing);

        // Warm the line so the measured access is a pure hit extraction.
        std::array<uint32_t, WARP_SIZE> warm{};
        for (uint32_t i = 0; i < WARP_SIZE; ++i) warm[i] = i * 4;
        f.ldst.accept(make_load_dispatch(0, 1, warm), /*cycle=*/1);
        f.settle_ldst();
        for (uint32_t i = 0; i < 4 * MEM_LATENCY + 4 * WARP_SIZE; ++i) f.tick();
        REQUIRE(f.cache.is_idle());

        // Lanes 0..7 at 16-byte stride (words 0,4,..,28), lanes 8..31
        // inactive: dynamic packing = one beat per quarter bank = 4 (the
        // floor); phased = 4 bank-serial beats in phase 0 + 3 empty-phase
        // beats = 7.
        std::array<uint32_t, WARP_SIZE> addrs{};
        for (uint32_t i = 0; i < 8; ++i) addrs[i] = i * 16;
        f.ldst.accept(make_load_dispatch(1, 2, addrs, /*active_mask=*/0xFFu), /*cycle=*/1);
        f.settle_ldst();

        const uint64_t busy_before = f.stats.line_port_busy_cycles;
        uint32_t guard = 0;
        while (f.stats.line_port_busy_cycles == busy_before && guard++ < 64) {
            f.tick();
        }
        for (uint32_t i = 0; i < 16; ++i) f.tick();
        return f.stats.line_port_busy_cycles - busy_before;
    };

    REQUIRE(occupancy_after_accept(L1BankPacking::DYNAMIC) == 4);
    REQUIRE(occupancy_after_accept(L1BankPacking::PHASED) == 7);
}

// ─────────────────────────────────────────────────────────────────────────────
// Regrant priority under MIXED beat counts (banked + phased charge).
// ─────────────────────────────────────────────────────────────────────────────
// §5.3.1 *Port model* names one order — FILL > secondary drain > HIT — and
// applies it "at each regrant". Under the banked charge the three contenders
// need not cost the same: a fill is always the fixed whole-line crossing,
// while a drain and a command each carry their own captured packing (the
// phased classifier produces costs in [4, 16]). The order is a fixed priority,
// so it must be insensitive to those counts and to how long each contender has
// been waiting. The cases below force all three to be eligible on one regrant
// cycle and pin who wins that grant and the two after it.

namespace {

// Cycle indices, into the observation log, of the events one contention run
// produces. `log.size()` is the not-found sentinel.
struct MixedPriorityRun {
    std::vector<CycleObservation> log;
    // All indices are overwritten with the `log.size()` sentinel before the
    // scan; SIZE_MAX here so a partially-built run can never alias index 0.
    size_t head_drain = SIZE_MAX;   // the long drain that holds the network
    size_t fill = SIZE_MAX;         // the contending fill, for a different line
    size_t tail_drain = SIZE_MAX;   // the second secondary of the same chain
    size_t cmd = SIZE_MAX;          // the waiting store hit
    size_t first_wait_fill = SIZE_MAX;
    size_t first_wait_drain = SIZE_MAX;
    size_t first_wait_cmd = SIZE_MAX;
    // The one cycle the probe command was not presented (the line-B primary's
    // staging slot); the unbroken-wait assertions rest on it preceding
    // first_wait_fill.
    size_t fill_primary_accept = SIZE_MAX;
};

// Builds a three-way contention behind one long lane<->line operation, then
// logs every cycle boundary from the chain primary's fill onward.
//
// Line A carries a load chain: a primary (warp 0) and two load secondaries
// whose packings are captured at allocation as `head_drain_cost` (warp 1) and
// `tail_drain_cost` (warp 2). The head secondary's drain is the long
// operation. While it holds the network: a primary miss on line B (warp 3,
// staged packing `fill_primary_cost`) returns and its fill is deferred, the
// tail secondary becomes the chain head and is deferred, and a store hit to
// the resident line C carrying `cmd_cost` is re-staged every cycle and
// refused. All three are therefore simultaneously eligible on the regrant the
// long drain releases, and they arrive in the reverse of the spec's priority
// order.
MixedPriorityRun run_mixed_priority(uint8_t head_drain_cost,
                                    uint8_t tail_drain_cost,
                                    uint8_t fill_primary_cost,
                                    uint8_t cmd_cost) {
    PortFixture f;   // 8 lanes per beat -> a 4-beat unconditional floor
    f.install_line(LINE_C, /*warp=*/3);   // resident probe line for the command

    const std::array<uint8_t, 3> chain_costs = {
        static_cast<uint8_t>(NARROW_BEATS), head_drain_cost, tail_drain_cost};
    for (uint32_t i = 0; i < 3; ++i) {
        f.evaluate_phase();
        f.gather_file.claim(i, static_cast<uint8_t>(i + 1), 0, 0, 0);
        f.stage_load(LINE_A, i, FULL_MASK, make_values(100 * (i + 1)), chain_costs[i]);
        f.commit_phase();
        f.evaluate_phase();
        REQUIRE(f.cache.next_cmd_ready());
        f.commit_phase();
    }
    REQUIRE(f.cache.secondary_mshr_count() == 2);

    // Nothing staged until the primary's fill installs, so the probe command
    // cannot perturb the setup.
    uint32_t guard = 0;
    while (!f.cache.current_last_fill_event().valid && guard++ < 64) {
        f.tick();
    }
    REQUIRE(f.cache.current_last_fill_event().valid);
    REQUIRE(f.cache.current_last_fill_event().line_addr == LINE_A);

    MixedPriorityRun run;
    run.log.push_back(f.observe());   // index 0: the primary's own fill cycle

    bool head_drain_seen = false;
    bool fill_primary_staged = false;
    size_t fill_primary_accept = 0;   // never 0: index 0 predates any staging
    for (uint32_t step = 0; step < 8 * WARP_SIZE; ++step) {
        f.evaluate_phase();
        if (head_drain_seen && !fill_primary_staged) {
            // A miss crosses no lane/line boundary at accept time, so it is
            // admitted while the head drain owns the network; its response
            // then returns inside that drain's occupancy. This is the one
            // cycle the probe command is not presented.
            REQUIRE_FALSE(f.gather_file.buffer(3).busy);
            f.gather_file.claim(3, /*dest_reg=*/4, 0, 0, 0);
            f.stage_load(LINE_B, 3, FULL_MASK, make_values(900), fill_primary_cost);
            fill_primary_staged = true;
            fill_primary_accept = run.log.size() + 1;   // processed next cycle
        } else {
            f.stage_store(LINE_C, /*warp=*/0, cmd_cost);
        }
        f.commit_phase();
        run.log.push_back(f.observe());
        if (!head_drain_seen && f.cache.current_last_drain_event().valid) {
            head_drain_seen = true;
        }
    }

    const size_t none = run.log.size();
    run.head_drain = none;
    run.fill = none;
    run.tail_drain = none;
    run.cmd = none;
    run.first_wait_fill = none;
    run.first_wait_drain = none;
    run.first_wait_cmd = none;
    for (size_t i = 1; i < run.log.size(); ++i) {
        const auto& cur = run.log[i];
        const auto& prev = run.log[i - 1];
        if (run.head_drain == none && cur.drain_event && cur.drain_warp == 1u) {
            run.head_drain = i;
        }
        if (run.fill == none && cur.fill_event && cur.fill_line == LINE_B) {
            run.fill = i;
        }
        if (run.tail_drain == none && cur.drain_event && cur.drain_warp == 2u) {
            run.tail_drain = i;
        }
        if (run.cmd == none && cur.cmd_ready && i != fill_primary_accept) {
            run.cmd = i;
        }
        if (run.first_wait_fill == none && cur.wait_fill > prev.wait_fill) {
            run.first_wait_fill = i;
        }
        if (run.first_wait_drain == none && cur.wait_drain > prev.wait_drain) {
            run.first_wait_drain = i;
        }
        if (run.first_wait_cmd == none && cur.wait_cmd > prev.wait_cmd) {
            run.first_wait_cmd = i;
        }
    }
    run.fill_primary_accept = fill_primary_accept;
    return run;
}

} // namespace

// The contended regrant resolves FILL > secondary drain > cmd whatever the
// three contenders were charged. Each arm re-runs the same contention with a
// different assignment of beat counts, including the arm where the command is
// the cheapest requester and the fill the most expensive primary. A port that
// broke ties by beat count -- shortest-job-first, or longest-held-first --
// would reorder at least one arm; a port that resolved the order once and
// queued the losers would reorder all of them, since the contenders arrive in
// the exact reverse of the priority order.
TEST_CASE("Cache line port: contended regrant holds FILL > secondary drain > cmd under mixed beat counts",
          "[cache][line_port][banked]") {
    struct Arm {
        uint8_t head_drain;
        uint8_t tail_drain;
        uint8_t fill_primary;
        uint8_t cmd;
    };
    // Every arm keeps a long head drain -- the operation whose release creates
    // the contended regrant -- and varies what the three contenders carry. All
    // costs are in the phased classifier's [4, 16] range.
    const std::array<Arm, 3> arms = {{
        {16, 5, 4, 6},     // command dearer than the fill, cheaper than the head
        {16, 5, 16, 16},   // command the dearest contender, fill primary likewise
        {16, 16, 8, 4},    // command the cheapest, sitting at the floor
    }};

    for (const Arm& arm : arms) {
        INFO("head_drain=" << static_cast<int>(arm.head_drain)
             << " tail_drain=" << static_cast<int>(arm.tail_drain)
             << " fill_primary=" << static_cast<int>(arm.fill_primary)
             << " cmd=" << static_cast<int>(arm.cmd));
        const auto run = run_mixed_priority(arm.head_drain, arm.tail_drain,
                                            arm.fill_primary, arm.cmd);
        const size_t none = run.log.size();
        REQUIRE(run.head_drain < none);
        REQUIRE(run.fill < none);
        REQUIRE(run.tail_drain < none);
        REQUIRE(run.cmd < none);

        // The head secondary's drain held the network for its own captured
        // packing, and the fill took the very first regrant after it.
        REQUIRE(run.fill == run.head_drain + arm.head_drain);
        // The fill was genuinely held off first -- it never preempts an
        // operation already in flight, whatever its own charge.
        REQUIRE(run.log[run.fill].wait_fill > 0);
        // On the cycle it wins, both lower-priority requesters are eligible
        // and both register one more cycle of network-busy waiting instead of
        // making progress.
        REQUIRE(run.log[run.fill].wait_drain == run.log[run.fill - 1].wait_drain + 1);
        REQUIRE(run.log[run.fill].wait_cmd == run.log[run.fill - 1].wait_cmd + 1);
        REQUIRE_FALSE(run.log[run.fill].cmd_ready);
        REQUIRE_FALSE(run.log[run.fill].drain_event);
        REQUIRE(run.log[run.fill].secondary_drains == 1);   // only the head so far

        // Back-to-back regrant: a fill installs the whole line, so it charges
        // the fixed whole-line crossing whatever its primary's packing was --
        // and the drain, not the command that has been refused far longer,
        // takes the network the moment it frees.
        REQUIRE(run.tail_drain == run.fill + NARROW_BEATS);
        REQUIRE(run.log[run.tail_drain].secondary_drains == 2);
        REQUIRE_FALSE(run.log[run.tail_drain].cmd_ready);
        REQUIRE(run.log[run.tail_drain].wait_cmd ==
                run.log[run.tail_drain - 1].wait_cmd + 1);

        // The command goes last, once the tail drain's own captured packing
        // retires.
        const uint32_t tail_beats =
            std::max<uint32_t>(NARROW_BEATS, arm.tail_drain);
        REQUIRE(run.cmd == run.tail_drain + tail_beats);
    }
}

// The priority is a decision taken at each regrant, not a queue ordered by
// arrival. In this run the contenders become eligible in the exact reverse of
// the order they are served: the command is being refused before the tail
// secondary becomes drainable, and both precede the fill's response by many
// cycles. A port that granted its longest-waiting requester -- or that latched
// the order at the moment the first requester began waiting -- would hand the
// regrant to the command.
TEST_CASE("Cache line port: regrant priority is re-decided at each grant, not queued by arrival",
          "[cache][line_port][banked]") {
    const auto run = run_mixed_priority(/*head_drain_cost=*/16, /*tail_drain_cost=*/5,
                                        /*fill_primary_cost=*/7, /*cmd_cost=*/9);
    const size_t none = run.log.size();
    REQUIRE(run.first_wait_cmd < none);
    REQUIRE(run.first_wait_drain < none);
    REQUIRE(run.first_wait_fill < none);
    REQUIRE(run.fill < none);
    REQUIRE(run.tail_drain < none);
    REQUIRE(run.cmd < none);

    // Arrival order: drain first, command second, fill last.
    REQUIRE(run.first_wait_drain < run.first_wait_cmd);
    REQUIRE(run.first_wait_cmd < run.first_wait_fill);
    // Premise of the unbroken-wait loop below: the one cycle the probe was
    // not presented (the line-B primary's staging slot) precedes the fill's
    // first refusal, so every cycle in the window had the command eligible.
    REQUIRE(run.fill_primary_accept < run.first_wait_fill);

    // Service order: the exact reverse of arrival for the command, and the
    // late-arriving fill ahead of both.
    REQUIRE(run.fill < run.tail_drain);
    REQUIRE(run.tail_drain < run.cmd);

    // The command's wait ran unbroken across the fill's whole arrival and
    // grant, so it was continuously eligible and simply lost every decision --
    // it did not lapse and re-enter behind the fill.
    for (size_t i = run.first_wait_fill; i <= run.fill; ++i) {
        REQUIRE(run.log[i].wait_cmd == run.log[i - 1].wait_cmd + 1);
    }
}
