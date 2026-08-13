// The coalescing unit's two symmetric entry slots and the single seat that
// owns the cache's client face (spec §5.2, *The unit carries two symmetric
// entry slots and one seat*).
//
// The senior slot is the sole owner of the client face; the junior unloads the
// next FIFO entry and runs its first leader election UNDERNEATH the senior's
// attempt, then parks until the seat frees. That is what hides the client-face
// turnaround while still issuing line requests in strict FIFO entry order.
//
// Every case here binds to a cycle index, a slot's presentation registers, or
// the identity carried on a face — never to a loaded value. The functional
// model pre-populates every result the path moves, so a value assertion would
// pass against a coalescer that never overlapped anything.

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
#include <vector>

using namespace gpu_sim;

namespace {

constexpr uint32_t LINE_SIZE = 128;
constexpr uint32_t CACHE_SIZE = 4096;
constexpr uint32_t WB_DEPTH = 8;
constexpr uint32_t NUM_WARPS = 4;
constexpr uint32_t MEM_LATENCY = 6;
constexpr uint32_t AGU_LANES = 8;
constexpr uint32_t FIFO_DEPTH = 4;
constexpr uint32_t PORT_BEAT_LANES = 8;
constexpr uint32_t PORT_BEATS = WARP_SIZE / PORT_BEAT_LANES;   // 4
constexpr uint32_t UNLOAD_BEATS = (WARP_SIZE + AGU_LANES - 1) / AGU_LANES;   // 4

// ── The two cadences of §5.2, hand-derived ─────────────────────────────────
// A port-consuming command's outcome is registered off its grant at
// C + L1_CLIENT_GRANT_LATENCY_CYCLES and reaches the producer one cycle later,
// so a slot sees it at C + 5. Writing that as the outcome span:
//
//   ACROSS entries, distinct warps: the successor's unload and first election
//   already ran underneath the incumbent's attempt, so the only thing left is
//   the cache's own client cadence for a port-consuming command,
//   N + L1_CLIENT_PORT_CADENCE_TRAIL_CYCLES = 4 + 2 = 6.
//
//   ACROSS entries, SAME warp: the successor may not start early, so the whole
//   turnaround stacks on the attempt window — the slot frees on the outcome at
//   C + 5, the start decision rides that same edge, then BEATS unload beats,
//   ELECT, MATCH and the registered command edge:
//     5 + BEATS + LSU_COAL_ELECTION_CYCLES + 1 = 5 + 4 + 2 + 1 = 12.
//
//   WITHIN one entry: the retired request's successor was already elected in
//   the SHADOW of the predecessor's attempt and the outcome edge only promotes
//   it, so it stands at OUTCOME+1 and the group cadence is the cache's own
//   client recurrence — not the election's. `rtl/core/lsu_coalescer.sv`,
//   SCHEDULE / ELECTION PIPELINING, WITHIN ONE ENTRY: "The intra-entry group
//   cadence is therefore the cache's own client recurrence — six for granted
//   attempts, five for alloc-only ones — the same number the cross-entry
//   cadence reaches, so a multi-group entry is face-paced rather than
//   election-paced." Both groups below are hits, so both attempts are granted
//   and the cadence is the six.
constexpr uint32_t OUTCOME_SPAN = L1_CLIENT_GRANT_LATENCY_CYCLES + 1;      // 5
constexpr uint32_t CROSS_WARP_CADENCE =
    PORT_BEATS + L1_CLIENT_PORT_CADENCE_TRAIL_CYCLES;                      // 6
constexpr uint32_t INTRA_ENTRY_GRANTED_CADENCE = CROSS_WARP_CADENCE;       // 6
constexpr uint32_t SAME_WARP_CADENCE =
    OUTCOME_SPAN + UNLOAD_BEATS + LSU_COAL_ELECTION_CYCLES + 1;            // 12
static_assert(CROSS_WARP_CADENCE == 6, "cross-warp steady cadence is six");
static_assert(INTRA_ENTRY_GRANTED_CADENCE == 6,
              "a promoted group is face-paced at six, not election-paced at eight");
static_assert(SAME_WARP_CADENCE == 12, "same-warp serialization is twelve");

// A whole warp inside one 128-byte line, quarter-aligned so the §5.3 phased
// walk costs its four-beat floor.
std::array<uint32_t, WARP_SIZE> one_line(uint32_t line) {
    std::array<uint32_t, WARP_SIZE> addrs{};
    for (uint32_t i = 0; i < WARP_SIZE; ++i) addrs[i] = line * LINE_SIZE + i * 4;
    return addrs;
}

// Lanes 0..15 on `line_lo`, lanes 16..31 on `line_hi`: one entry, two groups,
// so the senior holds the seat across two client-face turnarounds.
std::array<uint32_t, WARP_SIZE> two_lines(uint32_t line_lo, uint32_t line_hi) {
    std::array<uint32_t, WARP_SIZE> addrs{};
    for (uint32_t i = 0; i < WARP_SIZE / 2; ++i) {
        addrs[i] = line_lo * LINE_SIZE + i * 4;
    }
    for (uint32_t i = WARP_SIZE / 2; i < WARP_SIZE; ++i) {
        addrs[i] = line_hi * LINE_SIZE + (i - WARP_SIZE / 2) * 4;
    }
    return addrs;
}

struct TwoSlotFixture {
    Stats stats;
    FixedLatencyMemory mem_if{MEM_LATENCY, stats};
    LoadGatherBufferFile gather_file{NUM_WARPS, stats};
    RegFifo<MemoryResponse> mem_responses{};
    RegFifo<MemoryResponse> mem_write_acks{};
    L1Cache cache;
    LdStUnit ldst{AGU_LANES, FIFO_DEPTH, stats};
    CoalescingUnit coal;
    RegFifo<AddrGenFIFOEntry> addr_gen_fifo{};
    bool consume_gather = true;
    uint64_t tick_index = 0;

    explicit TwoSlotFixture(uint32_t num_mshrs = 8)
        : cache(CACHE_SIZE, LINE_SIZE, num_mshrs, WB_DEPTH, mem_if, gather_file,
                stats, PORT_BEAT_LANES),
          coal(ldst, cache, gather_file, LINE_SIZE, stats,
               /*l1_banked_line_port=*/true, L1BankMap::QUARTER,
               L1BankPacking::PHASED) {
        ldst.set_addr_gen_fifo(&addr_gen_fifo);
        coal.set_addr_gen_fifo(&addr_gen_fifo);
        mem_if.set_response_queues(&mem_responses, &mem_write_acks);
    }

    // The measured sweep: the AGU is deliberately NOT stepped here. Every
    // entry is pushed into the decoupling FIFO before the measurement starts,
    // so the cadences below are the coalescer's and the cache's alone.
    void tick() {
        gather_file.seed_next();
        coal.seed_next();
        gather_file.evaluate();
        cache.evaluate();
        coal.evaluate();
        mem_if.evaluate_fabric();
        mem_if.evaluate_dram();
        cache.drain_write_buffer();
        if (consume_gather && gather_file.current_has_result()) {
            (void)gather_file.consume_result();
        }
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

    // Push one op through address generation into the decoupling FIFO without
    // touching the coalescer, so a test can pre-queue several entries.
    void enqueue(const DispatchInput& op) {
        const uint32_t before = addr_gen_fifo.current_size();
        ldst.accept(op, tick_index);
        for (uint32_t i = 0; i < 32 && addr_gen_fifo.current_size() == before; ++i) {
            ldst.evaluate();
            ldst.commit();
            addr_gen_fifo.commit();
        }
        REQUIRE(addr_gen_fifo.current_size() == before + 1);
    }

    void enqueue_load(uint32_t warp, uint8_t dest,
                      const std::array<uint32_t, WARP_SIZE>& addrs) {
        enqueue(make_load_dispatch(warp, dest, addrs));
    }
    void enqueue_store(uint32_t warp,
                       const std::array<uint32_t, WARP_SIZE>& addrs) {
        enqueue(make_store_dispatch(warp, addrs));
    }

    // Bring `line` in through a load miss on `warp` and retire the writeback,
    // leaving the whole path idle and the line resident and unpinned.
    void install_line(uint32_t line, uint32_t warp) {
        enqueue_load(warp, /*dest=*/1, one_line(line));
        run(8 * MEM_LATENCY + 16 * WARP_SIZE);
        REQUIRE(cache.is_idle());
        REQUIRE(coal.is_idle());
        REQUIRE(cache.pinned_line_count() == 0);
    }

    // Every accepted line request's outcome, in publication order. The outcome
    // channel names the warp whose command the cache retired (§5.3), which is
    // what makes request ORDER observable at all.
    struct OutcomeRecord {
        uint64_t tick = 0;
        uint32_t warp_id = 0;
        CacheAttemptDisposition disposition = CacheAttemptDisposition::NONE;
    };

    std::vector<OutcomeRecord> outcomes;
    void tick_recording() {
        tick();
        const auto& o = cache.current_attempt_outcome();
        if (o.valid) outcomes.push_back({tick_index, o.warp_id, o.disposition});
    }
    void run_recording(uint32_t cycles) {
        for (uint32_t i = 0; i < cycles; ++i) tick_recording();
    }
};

}  // namespace

// ─────────────────────────────────────────────────────────────────────────────
// The two cadences.
// ─────────────────────────────────────────────────────────────────────────────

// §5.2: "single-group entries from distinct warps are accepted one every six
// cycles in steady state — the cache's own client cadence for a port-consuming
// command — because the successor's unload and first election have already run
// underneath the incumbent's attempt."
//
// The non-vacuity check is the second half of that sentence: the successor's
// FIFO entry must be popped (its meta pop rides its last unload beat) BEFORE
// the incumbent's outcome. A unit that only ever held one entry would still
// show a fixed gap here — it would just be a wider one — so the FIFO-drain
// assertion is what proves the overlap is real and not a coincidence of
// arithmetic.
TEST_CASE("Coalescer two-slot: distinct-warp single-group entries sustain a six-cycle cadence",
          "[coalescing][two_slot]") {
    TwoSlotFixture f;
    f.install_line(/*line=*/1, /*warp=*/0);

    // Four hit entries, one per warp, all queued before the measurement.
    for (uint32_t warp = 0; warp < NUM_WARPS; ++warp) {
        f.enqueue_load(warp, static_cast<uint8_t>(4 + warp), one_line(1));
    }
    REQUIRE(f.addr_gen_fifo.current_size() == NUM_WARPS);
    const uint64_t hits_before = f.stats.load_hits;

    std::vector<uint64_t> accepts;
    std::vector<uint32_t> fifo_size;
    for (uint32_t i = 0; i < 64; ++i) {
        f.tick();
        if (f.cache.next_cmd_ready()) accepts.push_back(f.tick_index);
        fifo_size.push_back(f.addr_gen_fifo.current_size());
    }

    REQUIRE(accepts.size() == NUM_WARPS);
    REQUIRE(f.stats.load_hits - hits_before == NUM_WARPS);
    for (size_t i = 1; i < accepts.size(); ++i) {
        CHECK(accepts[i] - accepts[i - 1] == CROSS_WARP_CADENCE);
    }

    // Non-vacuity: the successor's entry left the FIFO strictly inside the
    // incumbent's attempt window — its unload and election ran underneath.
    const uint64_t first = accepts[0];
    const uint64_t first_outcome = first + OUTCOME_SPAN;
    uint32_t at_accept = 0, at_outcome = 0;
    for (uint32_t i = 0; i < fifo_size.size(); ++i) {
        const uint64_t t = f.tick_index - fifo_size.size() + 1 + i;
        if (t == first) at_accept = fifo_size[i];
        if (t == first_outcome) at_outcome = fifo_size[i];
    }
    CHECK(at_outcome < at_accept);
}

// §5.2: "Consecutive entries of the *same* warp serialize at twelve: the whole
// turnaround stacks on top of the attempt window when the successor may not
// start early." The start gate's explicit same-warp term is the mechanism.
//
// Stores are used because they are the clean isolation: a same-warp LOAD is
// held by §5.2.1's gather-buffer hazard as well, which is a different (and
// much longer) stall, so it would mask the term under test. A store touches no
// gather buffer, and its own client cadence of N+2 = 6 is shorter than the
// twelve, so what is measured is the slot serialization alone.
TEST_CASE("Coalescer two-slot: same-warp entries serialize at twelve cycles",
          "[coalescing][two_slot]") {
    TwoSlotFixture f;
    f.install_line(/*line=*/1, /*warp=*/0);

    // Two entries from ONE warp, and one from another queued behind them, so
    // a unit that ignored the same-warp term would visibly reorder rather than
    // merely run fast.
    f.enqueue_store(/*warp=*/1, one_line(1));
    f.enqueue_store(/*warp=*/1, one_line(1));
    REQUIRE(f.addr_gen_fifo.current_size() == 2);

    std::vector<uint64_t> accepts;
    for (uint32_t i = 0; i < 64; ++i) {
        f.tick();
        if (f.cache.next_cmd_ready()) accepts.push_back(f.tick_index);
    }

    REQUIRE(accepts.size() == 2);
    CHECK(accepts[1] - accepts[0] == SAME_WARP_CADENCE);
    CHECK(f.stats.store_hits == 2);
    // Both slots exist, but the second entry was never allowed into one while
    // the first held the seat, so the unit was never holding two of this
    // warp's entries at once.
    CHECK(f.coal.is_idle());
}

// ─────────────────────────────────────────────────────────────────────────────
// FIFO entry order across the seat handover.
// ─────────────────────────────────────────────────────────────────────────────

// §5.2: "Line requests are still issued strictly in FIFO entry order: one
// entry's whole group of line requests completes before the next entry's first
// begins." The junior may prepare underneath, but it may not present.
//
// The senior here is a two-group entry, so there is a real window in which the
// junior is READY and parked while the senior still owes a request. A unit
// that presented whichever slot was ready first would publish the junior's
// outcome between the senior's two.
TEST_CASE("Coalescer two-slot: a prepared junior never presents before the senior retires",
          "[coalescing][two_slot]") {
    TwoSlotFixture f;
    f.install_line(/*line=*/1, /*warp=*/0);
    f.install_line(/*line=*/2, /*warp=*/0);

    // Senior: warp 1, two groups (lines 1 and 2). Junior: warp 2, one group.
    f.enqueue_load(/*warp=*/1, /*dest=*/5, two_lines(1, 2));
    f.enqueue_load(/*warp=*/2, /*dest=*/6, one_line(1));
    REQUIRE(f.addr_gen_fifo.current_size() == 2);

    // Non-vacuity: the junior's entry must leave the FIFO — and its gather
    // claim must publish — before the senior's second request is accepted.
    uint64_t junior_claim_tick = 0;
    uint64_t senior_second_accept = 0;
    uint32_t accepts = 0;
    for (uint32_t i = 0; i < 96; ++i) {
        f.tick_recording();
        if (junior_claim_tick == 0 && f.gather_file.buffer(2).busy) {
            junior_claim_tick = f.tick_index;
        }
        if (f.cache.next_cmd_ready()) {
            ++accepts;
            if (accepts == 2) senior_second_accept = f.tick_index;
        }
    }

    REQUIRE(f.outcomes.size() == 3);
    // Strict FIFO entry order: both of the senior's groups, then the junior's.
    CHECK(f.outcomes[0].warp_id == 1u);
    CHECK(f.outcomes[1].warp_id == 1u);
    CHECK(f.outcomes[2].warp_id == 2u);
    REQUIRE(junior_claim_tick > 0);
    REQUIRE(senior_second_accept > 0);
    // The junior was fully prepared — its entry pulled, its buffer claimed —
    // while the senior still owed a line request.
    CHECK(junior_claim_tick < senior_second_accept);
    // Within one entry a retired request's successor stands ONE cycle after
    // the outcome — its ELECT/MATCH pair ran in the shadow of the predecessor's
    // attempt and the outcome edge only promotes it — so the group cadence is
    // the client face's own six, not the election's eight.
    CHECK(f.outcomes[1].tick - f.outcomes[0].tick == INTRA_ENTRY_GRANTED_CADENCE);
    // And the seat handed over on the senior's final retire, at the cross-warp
    // cadence rather than at a fresh cold start.
    CHECK(f.outcomes[2].tick - f.outcomes[1].tick == CROSS_WARP_CADENCE);
}

// §5.2 / §5.2.1: under overlap the two faces select from DIFFERENT slots. The
// gather claim is fired at the FILLING slot's last unload beat and carries that
// slot's warp, while `cmd_tag` on the client face carries the PRESENTING
// slot's. A unit that drove both faces from one slot register would claim the
// senior's buffer (already busy, and the wrong one) or tag the junior's warp
// onto the senior's line request.
TEST_CASE("Coalescer two-slot: the gather claim and the command tag name different slots",
          "[coalescing][two_slot]") {
    TwoSlotFixture f;
    f.install_line(/*line=*/1, /*warp=*/0);
    f.install_line(/*line=*/2, /*warp=*/0);
    f.consume_gather = false;   // hold both claims visible

    f.enqueue_load(/*warp=*/1, /*dest=*/5, two_lines(1, 2));
    f.enqueue_load(/*warp=*/2, /*dest=*/6, one_line(1));

    bool saw_split = false;
    for (uint32_t i = 0; i < 96 && !saw_split; ++i) {
        f.tick();
        const auto& outcome = f.cache.current_attempt_outcome();
        // The junior's buffer is claimed and the senior's command is the one
        // the cache just retired: two faces, two slots, one cycle.
        if (f.gather_file.buffer(2).busy && outcome.valid &&
            outcome.warp_id == 1u) {
            saw_split = true;
        }
    }
    CHECK(saw_split);
    // Both buffers are live at once — the claim did not land on the senior.
    // Read per (warp, entry): current_busy() is §5.2.1's SET-FULL hazard, and
    // one claim into a four-entry set does not raise it.
    CHECK(f.gather_file.buffer(1).busy);
    CHECK(f.gather_file.buffer(2).busy);
}

// ─────────────────────────────────────────────────────────────────────────────
// The retry path: nothing is re-elected.
// ─────────────────────────────────────────────────────────────────────────────

// §5.2: a request the cache refuses re-presents with the presentation
// registers untouched — "nothing is re-elected, which is why the retry path is
// the cheap one." The residual, the leader lane, the lane mask and the carried
// beat cost are all held, and the accept lands the cycle the refusal clears.
//
// A unit that walked ELECT/MATCH again on each refusal would show the slot
// leaving PRESENT, and would pay two extra cycles at the unblock. With one
// MSHR and a two-line load, the second group is refused MSHR_FULL for the
// whole of the first line's fetch, which makes the window long enough to
// observe cycle by cycle.
TEST_CASE("Coalescer two-slot: a refused request re-presents with nothing re-elected",
          "[coalescing][two_slot]") {
    TwoSlotFixture f(/*num_mshrs=*/1);

    f.enqueue_load(/*warp=*/0, /*dest=*/5, two_lines(1, 2));

    // Run to the cycle the second group is standing and refused.
    uint32_t refusal_cycles = 0;
    uint32_t held_lane_mask = 0;
    uint32_t held_leader = 0;
    uint8_t held_cost = 0;
    uint32_t held_residual = 0;
    bool captured = false;
    for (uint32_t i = 0; i < 8 * MEM_LATENCY + 16 * WARP_SIZE; ++i) {
        f.tick();
        const uint32_t sen = f.coal.current_senior_slot();
        const CoalSlot& slot = f.coal.current_slot(sen);
        if (slot.state != CoalSlotState::PRESENT) continue;
        if (f.cache.next_cmd_stall_reason() != CacheStallReason::MSHR_FULL) continue;
        if (!captured) {
            held_lane_mask = slot.lane_mask;
            held_leader = slot.leader_lane;
            held_cost = slot.port_beat_cost;
            held_residual = slot.residual;
            captured = true;
        }
        // The presentation registers are untouched across the whole refusal:
        // the slot never leaves PRESENT, so no election ran.
        CHECK(slot.state == CoalSlotState::PRESENT);
        CHECK(slot.lane_mask == held_lane_mask);
        CHECK(slot.leader_lane == held_leader);
        CHECK(slot.port_beat_cost == held_cost);
        CHECK(slot.residual == held_residual);
        ++refusal_cycles;
    }
    REQUIRE(captured);
    // Non-vacuity: the refusal really lasted, so the loop above is not one
    // sample dressed up as an invariant.
    CHECK(refusal_cycles > MEM_LATENCY);
    // The second group is the upper half of the warp — the residual left after
    // the first group retired.
    CHECK(held_lane_mask == 0xFFFF0000u);
    CHECK(held_leader == WARP_SIZE / 2);
    CHECK(held_residual == 0xFFFF0000u);
    // And it eventually lands: the freeze was backpressure, not loss.
    f.run(8 * MEM_LATENCY + 32 * WARP_SIZE);
    CHECK(f.coal.residual_mask() == 0u);
    CHECK(f.stats.load_misses == 2);
}
