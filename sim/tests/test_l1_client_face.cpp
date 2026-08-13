// The L1 controller's client face and its registered response channel
// (spec §5.3 *The controller's own sequencing decisions*, §5.3.1, §5.3.2,
// §5.3.3, §5.6.1).
//
// The cache is a memoryless command consumer holding ONE command for the
// length of its attempt: the outcome cannot be known at the presentation
// cycle, so it travels back on a registered channel whose cycle depends on
// what the attempt actually did. Everything below binds to that channel, to a
// resource-exhaustion window, or to a grant cycle — never to a value, because
// the functional model pre-populates every value the cache moves and a
// data-only assertion passes against a datapath stubbed to zero cycles.
//
// Beat width here is the architectural banked quarter port: 8 lanes per beat,
// so a whole-warp crossing costs N = 4.

#include "catch.hpp"

#include "gpu_sim/timing/cache.h"
#include "gpu_sim/timing/load_gather_buffer.h"
#include "gpu_sim/timing/memory_interface.h"
#include "gpu_sim/stats.h"

#include <array>
#include <cstdint>
#include <vector>

using namespace gpu_sim;

namespace {

constexpr uint32_t CACHE_SIZE = 4096;
constexpr uint32_t LINE_SIZE = 128;
constexpr uint32_t NUM_SETS = CACHE_SIZE / LINE_SIZE;   // 32
constexpr uint32_t NUM_MSHRS = 4;
constexpr uint32_t WB_DEPTH = 4;
constexpr uint32_t NUM_WARPS = 4;
constexpr uint32_t MEM_LATENCY = 6;
constexpr uint32_t FULL_MASK = 0xFFFFFFFFu;

constexpr uint32_t PORT_BEAT_LANES = 8;
constexpr uint32_t PORT_BEATS = WARP_SIZE / PORT_BEAT_LANES;   // 4

// Distinct lines in distinct sets, so a pin or an install on one never
// interferes with another.
constexpr uint32_t LINE_A = 3;
constexpr uint32_t LINE_B = 9;

std::array<uint32_t, WARP_SIZE> values_from(uint32_t base) {
    std::array<uint32_t, WARP_SIZE> v{};
    for (uint32_t i = 0; i < WARP_SIZE; ++i) v[i] = base + i;
    return v;
}

// Cache + gather file + fixed-latency transport, driven one cycle at a time in
// TimingModel::tick()'s relative order. A command is staged BETWEEN
// evaluate_phase() and commit_phase() — the coalescer's own sweep position —
// so it stands on the client face on the following cycle, the same REGISTERED
// forward edge production uses.
struct FaceFixture {
    Stats stats;
    FixedLatencyMemory mem_if{MEM_LATENCY, stats};
    LoadGatherBufferFile gather_file{NUM_WARPS, stats};
    RegFifo<MemoryResponse> mem_responses{};
    RegFifo<MemoryResponse> mem_write_acks{};
    L1Cache cache;
    // Set false to hold write-through records in the buffer.
    bool drain_writes = true;
    // Stand-in for the writeback arbiter.
    bool consume_gather = true;
    uint64_t tick_index = 0;

    explicit FaceFixture(uint32_t num_mshrs = NUM_MSHRS)
        : cache(CACHE_SIZE, LINE_SIZE, num_mshrs, WB_DEPTH, mem_if, gather_file,
                stats, PORT_BEAT_LANES) {
        mem_if.set_response_queues(&mem_responses, &mem_write_acks);
    }

    void evaluate_phase() {
        gather_file.seed_next();
        gather_file.evaluate();
        cache.evaluate();
        mem_if.evaluate_fabric();
        mem_if.evaluate_dram();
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
        ++tick_index;
    }

    void tick() {
        evaluate_phase();
        commit_phase();
    }

    void run(uint32_t cycles) {
        for (uint32_t i = 0; i < cycles; ++i) tick();
    }

    void stage_load(uint32_t line, uint32_t warp, uint64_t issue_cycle,
                    uint32_t base_value = 0) {
        cache.set_next_load_cmd(line * LINE_SIZE, warp, FULL_MASK,
                                values_from(base_value), issue_cycle, /*pc=*/0,
                                /*raw_instruction=*/0,
                                static_cast<uint8_t>(PORT_BEATS));
    }

    void stage_store(uint32_t line, uint32_t warp, uint64_t issue_cycle) {
        cache.set_next_store_cmd(line, warp, issue_cycle, /*pc=*/0,
                                 /*raw_instruction=*/0,
                                 static_cast<uint8_t>(PORT_BEATS));
    }

    // Re-present a command every cycle — the producer-side retry the coalescer
    // runs — until the cache accepts it. Returns the tick of the accept.
    template <typename Stage>
    uint64_t present_until_accepted(Stage stage, uint32_t budget = 128) {
        for (uint32_t i = 0; i < budget; ++i) {
            evaluate_phase();
            const bool ready = cache.next_cmd_ready();
            if (!ready) stage();
            commit_phase();
            if (ready) return tick_index;
        }
        FAIL("command never accepted within the budget");
        return 0;
    }

    // Tick until `probe` is true, returning the tick index. Fails the test if
    // the budget runs out — a hang is the failure mode several of these cases
    // are guarding against, so the budget is the assertion.
    template <typename Probe>
    uint64_t run_until(Probe probe, uint32_t budget) {
        for (uint32_t i = 0; i < budget; ++i) {
            tick();
            if (probe()) return tick_index;
        }
        FAIL("condition never reached within the budget");
        return 0;
    }

    // Bring `line` in and retire the load that fetched it, leaving the cache
    // idle, the line resident and its chain pin cleared.
    void install_line(uint32_t line, uint32_t warp) {
        gather_file.claim(warp, /*entry=*/0, /*dest_reg=*/1, 0, 0, 0);
        (void)present_until_accepted([&] { stage_load(line, warp, 0); });
        run(4 * MEM_LATENCY + 16 * WARP_SIZE);
        REQUIRE(cache.is_idle());
        REQUIRE(cache.pinned_line_count() == 0);
    }
};

}  // namespace

// ─────────────────────────────────────────────────────────────────────────────
// Claim: the one-command-in-flight face covers the miss disposition too.
// ─────────────────────────────────────────────────────────────────────────────

// §5.3: a miss disposition is registered with its verdict and the MSHR file
// acts on it at C+3. That disposition sits INSIDE the one-command-in-flight
// client face, so a second command presented while it is pending is refused —
// it cannot land on the disposition register and displace the first miss.
//
// A face that only tracked port-consuming acts would accept the second command
// on C+1 and overwrite the pending disposition: the first miss would allocate
// nothing, issue no external read, and its warp would wait on a fill that is
// never fetched. This case therefore fails as a REFUSAL assertion long before
// it would fail as a hang.
TEST_CASE("L1 client face: a second command cannot displace a pending miss disposition",
          "[cache][client_face]") {
    FaceFixture f;
    f.gather_file.claim(/*warp=*/0, /*entry=*/0, /*dest_reg=*/1, 0, 0, 0);

    const uint64_t accept_a =
        f.present_until_accepted([&] { f.stage_load(LINE_A, /*warp=*/0, 11); });
    REQUIRE(f.stats.load_misses == 1);
    REQUIRE(f.cache.active_mshr_count() == 0);   // nothing allocates at the accept

    // The disposition acts at accept + L1_ACT_LATENCY_CYCLES; the face stays
    // held until the allocate-only cadence expires at accept + 5. Present a
    // DIFFERENT line the whole way and require every cycle to be refused.
    f.gather_file.claim(/*warp=*/1, /*entry=*/0, /*dest_reg=*/2, 0, 0, 0);
    for (uint32_t step = 1; step < L1_CLIENT_ALLOC_CADENCE_CYCLES; ++step) {
        f.evaluate_phase();
        CHECK_FALSE(f.cache.next_cmd_ready());
        f.stage_load(LINE_B, /*warp=*/1, 22);
        f.commit_phase();
    }

    // The first miss allocated on its own schedule, and it is line A's.
    CHECK(f.tick_index == accept_a + L1_CLIENT_ALLOC_CADENCE_CYCLES - 1);
    CHECK(f.cache.active_mshr_count() == 1);
    CHECK(f.stats.external_memory_reads == 1);
    bool holds_line_a = false;
    for (uint32_t i = 0; i < NUM_MSHRS; ++i) {
        const auto& e = f.cache.mshrs().current_at(i);
        if (e.valid && e.cache_line_addr == LINE_A) holds_line_a = true;
    }
    CHECK(holds_line_a);

    // The refused command is not lost: the producer's own retry lands it on
    // the next free cycle, one alloc cadence after the first.
    const uint64_t accept_b =
        f.present_until_accepted([&] { f.stage_load(LINE_B, /*warp=*/1, 22); });
    CHECK(accept_b - accept_a == L1_CLIENT_ALLOC_CADENCE_CYCLES);

    // Both misses are real primaries with their own entries and their own
    // external reads — no bogus id, no shared allocation.
    f.run(L1_ACT_LATENCY_CYCLES + 1);
    CHECK(f.cache.active_mshr_count() == 2);
    CHECK(f.cache.secondary_mshr_count() == 0);
    CHECK(f.stats.external_memory_reads == 2);

    // And the machine drains: neither line's fill was stranded.
    (void)f.run_until([&] { return f.cache.is_idle(); },
                      /*budget=*/8 * MEM_LATENCY + 32 * WARP_SIZE);
    CHECK(f.cache.active_mshr_count() == 0);
    CHECK(f.cache.pinned_line_count() == 0);
}

// ─────────────────────────────────────────────────────────────────────────────
// Claim: the chain pin's clear is decided at the RELEASE, over live contents.
// ─────────────────────────────────────────────────────────────────────────────

// §5.3.1: an MSHR entry is released one cycle after its drain's GRANT, and the
// chain pin rides that release. The clear is suppressed when anything still
// holds the line's chain open at the release — including a miss disposition
// that has been registered but has NOT allocated yet.
//
// The window is exactly one cycle wide at this geometry. Writing G for the
// install's grant:
//
//   G + N + 3          the install completes and the tag installs
//   G + N + 4          the primary's own GATHER replay is granted
//   G + N + 5          its release is presented — and the pin would clear,
//                      because at the grant the primary's next_in_chain was
//                      still INVALID
//
// A same-line load accepted at G + N + 2 misses (the tag is not installed
// until G + N + 3) and its disposition allocates at G + N + 5 — the same
// evaluate as the release. A clear carried from the drain's grant, or decided
// against `next_in_chain` alone, orphans that secondary behind the release
// that closed the chain: the pin goes away, no drain can ever run on the line
// again, and the entry and its warp's gather buffer are stuck forever. The
// budgeted drain assertion at the end is what catches that.
TEST_CASE("L1 client face: a secondary allocating on the release cycle keeps its line pinned",
          "[cache][client_face][mshr]") {
    FaceFixture f;
    f.gather_file.claim(/*warp=*/0, /*entry=*/0, /*dest_reg=*/1, 0, 0, 0);
    (void)f.present_until_accepted([&] { f.stage_load(LINE_A, /*warp=*/0, 1); });

    // The install's grant is the cycle the fill event is published.
    const uint64_t install_grant = f.run_until(
        [&] {
            const auto& ev = f.cache.current_last_fill_event();
            return ev.valid && !ev.deferred;
        },
        /*budget=*/4 * MEM_LATENCY + 16 * WARP_SIZE);
    REQUIRE(f.cache.pinned_line_count() == 0);   // the tag is not valid yet

    // Present the same-line load so the cache accepts it at G + N + 2.
    constexpr uint32_t kAcceptOffset = PORT_BEATS + 2;
    f.run(kAcceptOffset - 2);
    f.gather_file.claim(/*warp=*/1, /*entry=*/0, /*dest_reg=*/2, 0, 0, 0);
    f.evaluate_phase();
    f.stage_load(LINE_A, /*warp=*/1, 2);
    f.commit_phase();
    f.evaluate_phase();
    REQUIRE(f.cache.next_cmd_ready());
    f.commit_phase();
    REQUIRE(f.tick_index == install_grant + kAcceptOffset);
    REQUIRE(f.stats.load_misses == 2);          // it missed; it did not hit

    // G+N+3 install completes, G+N+4 primary replay granted, G+N+5 release
    // presented and the secondary's disposition allocates on the same edge.
    f.run(3);
    REQUIRE(f.tick_index == install_grant + PORT_BEATS + 5);
    CHECK(f.cache.pinned_line_count() == 1);    // the clear was suppressed
    CHECK(f.cache.active_mshr_count() == 1);    // primary released, secondary in
    CHECK(f.stats.mshr_merged_loads == 1);

    // The secondary is not orphaned: it drains against the still-pinned line,
    // its gather buffer completes, and the pin clears at its own release.
    (void)f.run_until([&] { return f.cache.is_idle(); },
                      /*budget=*/8 * MEM_LATENCY + 32 * WARP_SIZE);
    CHECK(f.stats.secondary_drain_cycles == 1);
    CHECK(f.cache.active_mshr_count() == 0);
    CHECK(f.cache.pinned_line_count() == 0);
    // One external read for the line, whatever the chain length.
    CHECK(f.stats.external_memory_reads == 1);
}

// ─────────────────────────────────────────────────────────────────────────────
// Claim: the registered outcome channel carries two cycles, and it is the
// ACTUAL resolution cycle — not a nominal schedule.
// ─────────────────────────────────────────────────────────────────────────────

// §5.3: `attempt_retire = grant_hit || alloc_valid`, so a port-consuming
// command's outcome is registered off its GRANT and an allocate-only one off
// its allocate, one cycle earlier. Both carry the command's own metadata, which
// a routing consumer reads (§5.2's outcome pass).
TEST_CASE("L1 client face: the outcome channel carries populated metadata on both dispositions",
          "[cache][client_face]") {
    SECTION("a granted load hit publishes GRANTED at its grant, with its own warp") {
        FaceFixture f;
        f.install_line(LINE_A, /*warp=*/0);
        f.gather_file.claim(/*warp=*/2, /*entry=*/0, /*dest_reg=*/7, 0, 0, 0);

        const uint64_t accept = f.present_until_accepted(
            [&] { f.stage_load(LINE_A, /*warp=*/2, /*issue_cycle=*/4242); });
        REQUIRE(f.stats.load_hits == 1);

        // Nothing publishes before the grant at accept + 4.
        for (uint32_t step = 1; step < L1_CLIENT_GRANT_LATENCY_CYCLES; ++step) {
            f.tick();
            CHECK_FALSE(f.cache.current_attempt_outcome().valid);
        }
        f.tick();
        REQUIRE(f.tick_index == accept + L1_CLIENT_GRANT_LATENCY_CYCLES);
        const auto& outcome = f.cache.current_attempt_outcome();
        REQUIRE(outcome.valid);
        CHECK(outcome.disposition == CacheAttemptDisposition::GRANTED);
        CHECK(outcome.warp_id == 2u);
        CHECK_FALSE(outcome.is_store);
        CHECK(outcome.issue_cycle == 4242u);
        // Exactly one cycle of validity: the channel is an event, not a level.
        f.tick();
        CHECK_FALSE(f.cache.current_attempt_outcome().valid);
    }

    SECTION("a granted store publishes GRANTED marked as a store") {
        FaceFixture f;
        f.drain_writes = false;

        const uint64_t accept = f.present_until_accepted(
            [&] { f.stage_store(LINE_B, /*warp=*/3, /*issue_cycle=*/777); });
        REQUIRE(f.stats.write_around_store_misses == 1);

        f.run(L1_CLIENT_GRANT_LATENCY_CYCLES);
        REQUIRE(f.tick_index == accept + L1_CLIENT_GRANT_LATENCY_CYCLES);
        const auto& outcome = f.cache.current_attempt_outcome();
        REQUIRE(outcome.valid);
        CHECK(outcome.disposition == CacheAttemptDisposition::GRANTED);
        CHECK(outcome.warp_id == 3u);
        CHECK(outcome.is_store);
        CHECK(outcome.issue_cycle == 777u);
    }

    SECTION("an allocate-only miss publishes ALLOCATED one cycle earlier") {
        FaceFixture f;
        f.gather_file.claim(/*warp=*/1, /*entry=*/0, /*dest_reg=*/4, 0, 0, 0);

        const uint64_t accept = f.present_until_accepted(
            [&] { f.stage_load(LINE_A, /*warp=*/1, /*issue_cycle=*/99); });
        REQUIRE(f.stats.load_misses == 1);

        for (uint32_t step = 1; step < L1_ACT_LATENCY_CYCLES; ++step) {
            f.tick();
            CHECK_FALSE(f.cache.current_attempt_outcome().valid);
        }
        f.tick();
        REQUIRE(f.tick_index == accept + L1_ACT_LATENCY_CYCLES);
        const auto& outcome = f.cache.current_attempt_outcome();
        REQUIRE(outcome.valid);
        CHECK(outcome.disposition == CacheAttemptDisposition::ALLOCATED);
        CHECK(outcome.warp_id == 1u);
        CHECK_FALSE(outcome.is_store);
        CHECK(outcome.issue_cycle == 99u);
        // One cycle ahead of the granted class, which is the whole point of
        // the two-cycle channel.
        CHECK(L1_ACT_LATENCY_CYCLES + 1 == L1_CLIENT_GRANT_LATENCY_CYCLES);
    }
}

// §5.3 / §5.2: `PORT_BUSY` is re-tested each cycle against the verdict already
// in hand, so the attempt WAITS IN PLACE and its outcome lands on the cycle it
// really resolved. A producer that assumed the unobstructed schedule would
// retire the attempt — and advance its residual — while the cache was still
// bidding for the network.
//
// The contention is built from the fill FSM's own schedule: a fill taken at B
// is granted its install at B+5 and holds the network for its four beats
// through B+8. A hit accepted at B+4 has its nominal grant at B+8, inside that
// window, so it is refused at B+8 and B+9 and granted at B+10.
TEST_CASE("L1 client face: an attempt that loses the network publishes no outcome until its grant",
          "[cache][client_face][line_port]") {
    FaceFixture f;
    f.install_line(LINE_A, /*warp=*/0);
    f.consume_gather = false;

    // Start a miss on a different set; its fill will contend with the hit.
    f.gather_file.claim(/*warp=*/1, /*entry=*/0, /*dest_reg=*/3, 0, 0, 0);
    (void)f.present_until_accepted([&] { f.stage_load(LINE_B, /*warp=*/1, 5); });

    // The cycle after the response becomes visible is B, the fill FSM's
    // descriptor read.
    const uint64_t before_b = f.run_until(
        [&] { return f.mem_if.current_has_response(); },
        /*budget=*/4 * MEM_LATENCY + 16 * WARP_SIZE);
    const uint64_t b_cycle = before_b + 1;
    const uint64_t install_grant =
        b_cycle + L1_FILL_ARBITRATION_CYCLES + L1_RANK_LATENCY_CYCLES;

    // Present the hit so it is accepted at B+3 — nominal grant B+7, the
    // install's second beat.
    f.gather_file.claim(/*warp=*/2, /*entry=*/0, /*dest_reg=*/8, 0, 0, 0);
    f.run(2);
    f.evaluate_phase();
    f.stage_load(LINE_A, /*warp=*/2, /*issue_cycle=*/31);
    f.commit_phase();
    f.evaluate_phase();
    REQUIRE(f.cache.next_cmd_ready());
    f.commit_phase();
    const uint64_t accept = f.tick_index;
    REQUIRE(accept == b_cycle + 3);
    REQUIRE(f.stats.load_hits == 1);
    const uint64_t waits_before = f.stats.line_port_wait_cmd_cycles;

    // The unobstructed grant would be accept + 4 = install_grant + 3, still
    // inside the install's four beats. Nothing publishes there.
    const uint64_t nominal_grant = accept + L1_CLIENT_GRANT_LATENCY_CYCLES;
    const uint64_t actual_grant = install_grant + PORT_BEATS;
    REQUIRE(actual_grant == nominal_grant + 2);
    for (uint64_t t = accept + 1; t <= nominal_grant; ++t) {
        f.tick();
        CHECK_FALSE(f.cache.current_attempt_outcome().valid);
    }
    f.tick();
    CHECK_FALSE(f.cache.current_attempt_outcome().valid);   // still bidding
    f.tick();
    REQUIRE(f.tick_index == actual_grant);
    const auto& outcome = f.cache.current_attempt_outcome();
    REQUIRE(outcome.valid);
    CHECK(outcome.disposition == CacheAttemptDisposition::GRANTED);
    CHECK(outcome.warp_id == 2u);
    CHECK(outcome.issue_cycle == 31u);
    // Exactly the two cycles the act re-bid and lost.
    CHECK(f.stats.line_port_wait_cmd_cycles - waits_before == 2u);
}

// ─────────────────────────────────────────────────────────────────────────────
// Claim: the transport's read-ordering screen (§5.3.2, §5.6.1).
// ─────────────────────────────────────────────────────────────────────────────

// §5.6.1: the screen's any-match verdict is registered, so every read head is
// ineligible for exactly one cycle — and a pending write must NOT take the
// wrapper face during that cycle. Letting one in would grant the channel on
// the strength of a verdict that has not been computed, weakening strict
// reads-first into "reads-first unless a write was ready first".
//
// The store is to a DIFFERENT line, so the screen never matches: what holds
// the write back is the warm-up alone. Non-vacuity is the assertion that the
// write record was already committed in the buffer on the warm-up cycle — with
// an empty buffer the case would prove nothing.
TEST_CASE("L1 client face: a pending write does not overtake a warming-up read",
          "[cache][client_face][read_screen]") {
    FaceFixture f;
    f.gather_file.claim(/*warp=*/0, /*entry=*/0, /*dest_reg=*/1, 0, 0, 0);

    // A written-around store first: its compose tap stages the record at
    // grant + N + 4 and the buffer publishes it the cycle after, while the
    // client face frees at the ordinary N+2 (rtl/core/lsu_l1.sv Sustained
    // rates — the two record slots keep the record path out of a store's
    // period), so the load is held back deliberately until its own allocate
    // lands on the record's commit cycle. That is the cycle a pending write and a
    // warming-up read actually contend, and it is what this case is about.
    const uint64_t store_accept =
        f.present_until_accepted([&] { f.stage_store(LINE_B, /*warp=*/0, 1); });
    const uint64_t record_commit = store_accept + L1_CLIENT_GRANT_LATENCY_CYCLES +
                                   PORT_BEATS + L1_STORE_RECORD_TRAIL_CYCLES + 1;
    const uint64_t load_present = record_commit - L1_ACT_LATENCY_CYCLES;
    // present_until_accepted stages on the cycle it finds the face free and
    // the cache takes the command the cycle after (the registered command
    // slot), so stop two cycles short of the intended accept.
    while (f.tick_index + 2 < load_present) f.tick();
    const uint64_t load_accept =
        f.present_until_accepted([&] { f.stage_load(LINE_A, /*warp=*/0, 2); });
    REQUIRE(load_accept == load_present);
    REQUIRE(f.stats.write_around_store_misses == 1);
    REQUIRE(f.stats.load_misses == 1);

    // Log the committed observables cycle by cycle.
    struct Sample {
        size_t wb_size = 0;
        uint64_t reads = 0;
        uint64_t writes = 0;
    };
    std::vector<Sample> log;
    log.push_back({f.cache.write_buffer_size(), f.stats.external_memory_reads,
                   f.stats.external_memory_writes});
    for (uint32_t i = 0; i < 32; ++i) {
        f.tick();
        log.push_back({f.cache.write_buffer_size(), f.stats.external_memory_reads,
                       f.stats.external_memory_writes});
    }

    size_t read_at = 0, write_at = 0;
    for (size_t i = 1; i < log.size(); ++i) {
        if (read_at == 0 && log[i].reads > log[i - 1].reads) read_at = i;
        if (write_at == 0 && log[i].writes > log[i - 1].writes) write_at = i;
    }
    REQUIRE(read_at > 0);
    REQUIRE(write_at > 0);

    // The read's queue entry is pushed at the allocate, C + 3, and pays one
    // warm-up cycle before it is submitted.
    constexpr uint32_t kScreenWarmUpCycles = 1;
    const size_t accept_index =
        static_cast<size_t>(load_accept - (f.tick_index - (log.size() - 1)));
    CHECK(read_at == accept_index + L1_ACT_LATENCY_CYCLES + kScreenWarmUpCycles);
    // Reads take the wrapper face strictly over writes.
    CHECK(write_at > read_at);
    // Non-vacuity: the write was sitting in the committed buffer, ready to
    // drain, on the read head's warm-up cycle — and still did not go.
    CHECK(log[read_at - 1].wb_size >= 1);
    CHECK(log[read_at - 1].writes == 0);
    // A different line, so the screen itself never fired.
    CHECK(f.stats.read_screen_hold_cycles == 0);
}

// §5.6.1: the +1 is per read SUBMISSION, not a one-off startup cost. Two
// successive primaries each pay it, measured from their own allocate.
TEST_CASE("L1 client face: every external read submission pays one warm-up cycle",
          "[cache][client_face][read_screen]") {
    FaceFixture f;
    f.gather_file.claim(/*warp=*/0, /*entry=*/0, /*dest_reg=*/1, 0, 0, 0);
    f.gather_file.commit();

    std::vector<uint64_t> allocate_ticks;
    std::vector<uint64_t> submit_ticks;
    uint32_t last_mshrs = 0;
    uint64_t last_reads = 0;

    auto observe = [&] {
        if (f.cache.active_mshr_count() > last_mshrs) {
            allocate_ticks.push_back(f.tick_index);
            last_mshrs = f.cache.active_mshr_count();
        }
        if (f.stats.external_memory_reads > last_reads) {
            submit_ticks.push_back(f.tick_index);
            last_reads = f.stats.external_memory_reads;
        }
    };

    (void)f.present_until_accepted([&] { f.stage_load(LINE_A, /*warp=*/0, 1); });
    observe();
    f.gather_file.claim(/*warp=*/1, /*entry=*/0, /*dest_reg=*/2, 0, 0, 0);
    for (uint32_t i = 0; i < 4; ++i) { f.tick(); observe(); }
    (void)f.present_until_accepted([&] { f.stage_load(LINE_B, /*warp=*/1, 2); });
    observe();
    for (uint32_t i = 0; i < 8; ++i) { f.tick(); observe(); }

    REQUIRE(allocate_ticks.size() == 2);
    REQUIRE(submit_ticks.size() == 2);
    // The allocate is one cycle ahead of the entry becoming visible in the
    // committed file, so the observed allocate tick already includes it; the
    // submission is one further cycle out, and that cycle is the warm-up.
    constexpr uint32_t kScreenWarmUpCycles = 1;
    CHECK(submit_ticks[0] - allocate_ticks[0] == kScreenWarmUpCycles);
    CHECK(submit_ticks[1] - allocate_ticks[1] == kScreenWarmUpCycles);
    CHECK(f.stats.read_screen_hold_cycles == 0);
}

// ─────────────────────────────────────────────────────────────────────────────
// Claim: the store turnaround is ROW-qualified.
// ─────────────────────────────────────────────────────────────────────────────

// §5.3.1 *Port model*: a reader of the row a writer is still composing into is
// refused until the writer's last array write has been accepted, at G+N+2, so
// the first same-row read grant lands at G+N+3. A reader of a DIFFERENT row
// pays nothing beyond the network's own regrant at G+N.
//
// The only reader that can be granted inside a writer's window is a drain (a
// client command's own face cadence always outlasts it), so the probe is a
// primary's GATHER replay racing a written-around store's compose. Both arms
// run the identical schedule and differ only in the store's set, which is what
// makes the pair the row qualification rather than two unrelated observations.
//
// A turnaround that was not row-qualified would charge the different-row arm
// the same three cycles; one that did not exist at all would let the same-row
// arm replay at G+N.
TEST_CASE("L1 client face: the store turnaround blocks a same-row reader and frees a different-row one",
          "[cache][client_face][line_port]") {
    // Returns the cycles the primary's replay spent refused, with `store_line`
    // composing into the fill's set or into another one.
    auto replay_wait_for = [](uint32_t store_line) {
        FaceFixture f;
        f.drain_writes = false;
        f.consume_gather = false;
        f.gather_file.claim(/*warp=*/0, /*entry=*/0, /*dest_reg=*/1, 0, 0, 0);
        (void)f.present_until_accepted([&] { f.stage_load(LINE_A, /*warp=*/0, 1); });

        // B is the cycle after the response becomes visible; the install is
        // granted at B+5 and holds the network for its four beats, leaving
        // B+9..B+12 free before the replay is due.
        const uint64_t before_b = f.run_until(
            [&] { return f.mem_if.current_has_response(); },
            /*budget=*/4 * MEM_LATENCY + 16 * WARP_SIZE);
        const uint64_t install_grant =
            before_b + 1 + L1_FILL_ARBITRATION_CYCLES + L1_RANK_LATENCY_CYCLES;

        // Accept the store at G+2 so its own grant lands at G+6 — inside the
        // window the install has vacated and before the replay is eligible.
        f.run(install_grant - f.tick_index);
        f.evaluate_phase();
        f.stage_store(store_line, /*warp=*/1, 2);
        f.commit_phase();
        f.evaluate_phase();
        REQUIRE(f.cache.next_cmd_ready());
        f.commit_phase();
        REQUIRE(f.tick_index == install_grant + 2);
        REQUIRE(f.stats.write_around_store_misses == 1);

        const uint64_t waits_before = f.stats.line_port_wait_drain_cycles;
        // Run past the replay: the store's compose occupies G+6..G+9, and the
        // replay follows at G+10 or, blocked, at G+13.
        f.run(2 * (PORT_BEATS + L1_ROW_TURNAROUND_TRAIL_CYCLES) + 8);
        REQUIRE(f.gather_file.buffer(0).filled_count == WARP_SIZE);
        return f.stats.line_port_wait_drain_cycles - waits_before;
    };

    // LINE_A's set is LINE_A % NUM_SETS; a line one whole cache apart shares
    // it with a different tag, so the store is written around into the same
    // ROW the install is filling.
    const uint64_t same_row = replay_wait_for(LINE_A + NUM_SETS);
    const uint64_t other_row = replay_wait_for(LINE_B);

    CHECK(same_row - other_row == L1_ROW_TURNAROUND_TRAIL_CYCLES);
    CHECK(other_row > 0);   // both arms wait out the store's own beats
}

// ─────────────────────────────────────────────────────────────────────────────
// Claim: the MSHR occupancy window ends at the entry's OWN drain.
// ─────────────────────────────────────────────────────────────────────────────

// §5.3.1: "the primary MSHR entry is released at its own drain, not at its
// install — its metadata is what the drain replays with — so a primary's
// occupancy, like a secondary's, ends when its own drain runs, and the
// `MSHR_FULL` window is correspondingly wider than a free-at-install file's."
// The release is presented one cycle after the drain's GRANT, and the file is
// registered, so the slot is first reusable at grant + 2.
//
// Anchored on the install's grant G, with N the fill's four beats:
//
//   G + N + 3   the install completes and the tag installs
//   G + N + 4   the primary's own GATHER replay is granted — the release is
//               staged here, because the grant is the last cycle the entry's
//               metadata is read
//   G + N + 5   the release is presented; the file still answers "full" to a
//               lookup on this cycle
//   G + N + 6   the slot is reusable
//
// A file that freed at the install would admit the waiting miss at G + N + 4,
// two cycles early, and — worse — would hand the replay a recycled entry. The
// case measures the WIDTH, so both the early-free and a hypothetical
// free-at-drain-completion form fail it.
TEST_CASE("L1 client face: an MSHR slot is reusable two cycles after its own drain's grant",
          "[cache][client_face][mshr]") {
    FaceFixture f(/*num_mshrs=*/1);
    f.consume_gather = false;
    f.gather_file.claim(/*warp=*/0, /*entry=*/0, /*dest_reg=*/1, 0, 0, 0);

    (void)f.present_until_accepted([&] { f.stage_load(LINE_A, /*warp=*/0, 1); });
    const uint64_t install_grant = f.run_until(
        [&] {
            const auto& ev = f.cache.current_last_fill_event();
            return ev.valid && !ev.deferred;
        },
        /*budget=*/4 * MEM_LATENCY + 16 * WARP_SIZE);
    REQUIRE(f.cache.active_mshr_count() == 1);

    // A second miss to a different set has nowhere to go until the primary's
    // own drain releases the one slot. Present it every cycle, exactly as the
    // coalescer's producer-side retry does.
    f.gather_file.claim(/*warp=*/1, /*entry=*/0, /*dest_reg=*/2, 0, 0, 0);
    const uint64_t mshr_stalls_before = f.stats.mshr_stall_cycles;
    const uint64_t accept_b =
        f.present_until_accepted([&] { f.stage_load(LINE_B, /*warp=*/1, 2); });

    constexpr uint32_t kReleaseVisibleCycles = L1_MSHR_RELEASE_LAG_CYCLES + 1;
    const uint64_t drain_grant =
        install_grant + PORT_BEATS + L1_ARRAY_RESULT_TRAIL_CYCLES +
        L1_REPLAY_RANK_CYCLES;
    CHECK(accept_b == drain_grant + kReleaseVisibleCycles);
    CHECK(accept_b == install_grant + PORT_BEATS + 6);
    // The window really bit: the second miss was refused on the file, not
    // merely late.
    CHECK(f.stats.mshr_stall_cycles > mshr_stalls_before);
    // The primary's lanes came from its own replay, which is what the entry
    // had to survive for.
    f.run(PORT_BEATS + L1_ARRAY_RESULT_TRAIL_CYCLES);
    CHECK(f.gather_file.buffer(0).filled_count == WARP_SIZE);
}
