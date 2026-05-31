// Adversarial tests for the shared-memory (scratchpad) timing path.
//
// Spec oracle: resources/gpu_architectural_spec.md §5.7 (Shared Memory /
// Scratchpad: per-SM scope, 32-bank mapping, bank-conflict serialization,
// fixed BRAM latency, no sync), §2.4 (Shared Memory Access: encoding,
// word-only, GPR-only, byte-addressed), and the implementation plan
// project-plans/i-want-to-plan-vectorized-treasure.md "Bank-conflict model".
//
// Every expected cycle below is derived BY HAND from the spec/plan, not
// copied from simulator output. Each test binds to a specific timing claim
// (see the per-section comments) and is written so it would FAIL if the
// timing code were stubbed to 0 cycles, or the bank-conflict residual loop
// were replaced with `return 1`.
//
// Tested invariants:
//   * `bank_conflict_degree` purity: all-same-word -> 1; stride-1 distinct ->
//     1; stride-num_banks -> WARP_SIZE; k-way conflict for k in {2,4,8,16,32};
//     mixed broadcast + conflict (broadcast merge BEFORE bank-residual count).
//   * `SharedMemoryUnit` occupancy = bram_latency + degree for degree in
//     {1,2,4,8,16,32}; result NOT visible before the last cycle.
//   * Stats: shared_mem_loads / shared_mem_stores / shared_mem_bank_conflicts
//     (= sigma(degree-1)) / shared_mem_conflict_histogram[degree-1] increment
//     exactly per access at FIFO pop, on the correct counter.
//   * x0-destined SHLD: drained to completion, NO writeback presented,
//     loads_dropped_x0 increments.

#include "catch.hpp"

#include "gpu_sim/stats.h"
#include "gpu_sim/timing/ldst_unit.h"
#include "gpu_sim/timing/reg.h"
#include "gpu_sim/timing/shared_memory_unit.h"
#include "gpu_sim/timing/writeback_arbiter.h"
#include "gpu_sim/timing/scoreboard.h"
#include "gpu_sim/trace_event.h"
#include "gpu_sim/types.h"

#include <array>
#include <cstdint>

using namespace gpu_sim;

namespace {

constexpr uint32_t kDefaultBanks = 32;
constexpr uint32_t kDefaultBramLatency = 1;

// Build a SHLD/SHST AddrGenFIFOEntry directly from a per-lane address vector.
// `is_load` selects SHLD vs SHST; `dest_reg` is the architectural rd (set to 0
// to model x0-destined SHLD drops).
AddrGenFIFOEntry make_shared_entry(uint32_t warp_id, uint8_t dest_reg,
                                   bool is_load,
                                   const std::array<uint32_t, WARP_SIZE>& addrs) {
    AddrGenFIFOEntry e;
    e.valid = true;
    e.warp_id = warp_id;
    e.dest_reg = dest_reg;
    e.is_load = false;        // global-mem flags are off; shared flags drive routing
    e.is_store = false;
    e.issue_cycle = 0;
    e.trace.warp_id = warp_id;
    e.trace.pc = 0x100;
    e.trace.is_load = false;
    e.trace.is_store = false;
    e.trace.is_shared_load = is_load;
    e.trace.is_shared_store = !is_load;
    e.trace.mem_addresses = addrs;
    e.trace.decoded.rd = dest_reg;
    e.trace.decoded.has_rd = is_load;
    for (uint32_t i = 0; i < WARP_SIZE; ++i) {
        e.trace.results[i] = 0xA000 + i;  // distinguishable per-lane values
        e.trace.mem_size[i] = 4;
    }
    return e;
}

// All 32 lanes read the same word (broadcast).
std::array<uint32_t, WARP_SIZE> all_same_word(uint32_t word_idx) {
    std::array<uint32_t, WARP_SIZE> a{};
    a.fill(word_idx << 2);
    return a;
}

// Stride-1 word addresses: lane i -> word (base + i).
std::array<uint32_t, WARP_SIZE> stride1_words(uint32_t base_word = 0) {
    std::array<uint32_t, WARP_SIZE> a{};
    for (uint32_t i = 0; i < WARP_SIZE; ++i) a[i] = (base_word + i) << 2;
    return a;
}

// Stride-`num_banks` distinct words: every lane lands in bank 0, but each lane
// reads a DIFFERENT word -> WARP_SIZE-way conflict on bank 0.
std::array<uint32_t, WARP_SIZE> all_one_bank_distinct(uint32_t num_banks) {
    std::array<uint32_t, WARP_SIZE> a{};
    for (uint32_t i = 0; i < WARP_SIZE; ++i) a[i] = (i * num_banks) << 2;
    return a;
}

// k-way conflict generator. Lanes are partitioned into (WARP_SIZE / k) groups
// of size k; each group has all k lanes mapping to a DIFFERENT word but the
// SAME bank, so each group's bank requires k cycles. With WARP_SIZE/k groups
// using distinct banks, the worst-case bank still requires k cycles. (When
// WARP_SIZE/k > num_banks the groups reuse banks but the max-distinct-words-
// per-bank only grows, never shrinks; the tests below avoid that regime.)
//
// Encoding: group g, lane-within-group j -> word = g + j * num_banks.
//   bank(g, j) = (g + j*num_banks) & (num_banks-1) = g (j*num_banks zeros out).
//   So every (g, j) maps to bank g; the j varies -> distinct words per bank g.
std::array<uint32_t, WARP_SIZE> k_way_conflict(uint32_t k, uint32_t num_banks) {
    std::array<uint32_t, WARP_SIZE> a{};
    const uint32_t groups = WARP_SIZE / k;
    for (uint32_t lane = 0; lane < WARP_SIZE; ++lane) {
        const uint32_t g = lane / k;
        const uint32_t j = lane % k;
        const uint32_t group_bank = g % num_banks;
        const uint32_t word = group_bank + j * num_banks;
        a[lane] = word << 2;
    }
    (void)groups;
    return a;
}

// Drive the SharedMemoryUnit until it pops the front entry, then return the
// committed cycles_remaining. evaluate() then commit() applies the staged pop
// to the cross-stage FIFO; the unit reads its own committed busy_ next cycle.
//
// The unit's evaluate() reads the cross-stage FIFO front THROUGH the LdStUnit
// back-pointer when present, otherwise directly through the shared_mem_fifo_
// back-pointer. The tests below set ldst_=nullptr to use the direct path.

}  // namespace

// ---------------------------------------------------------------------------
// bank_conflict_degree purity tests (claim 2, 3, 13).
// ---------------------------------------------------------------------------

TEST_CASE("bank_conflict_degree: all-same-word broadcast collapses to 1 cycle",
          "[shared_memory]") {
    // Plan: "Lanes reading the SAME word are merged into one access (broadcast),
    // regardless of bank." All 32 lanes read word 7 -> only one word to service
    // -> 1 cycle, regardless of which bank word 7 falls in.
    REQUIRE(bank_conflict_degree(all_same_word(7), 32) == 1);
    REQUIRE(bank_conflict_degree(all_same_word(0), 32) == 1);
    REQUIRE(bank_conflict_degree(all_same_word(0x10000), 32) == 1);
    // Also true for smaller bank configs.
    REQUIRE(bank_conflict_degree(all_same_word(3), 16) == 1);
    REQUIRE(bank_conflict_degree(all_same_word(3), 4) == 1);
}

TEST_CASE("bank_conflict_degree: stride-1 distinct words -> conflict-free 1 cycle",
          "[shared_memory]") {
    // Spec: "consecutive words fall in consecutive banks." Stride-1 word
    // addresses with num_banks==32 put each lane in its own bank -> 1 cycle.
    REQUIRE(bank_conflict_degree(stride1_words(0), 32) == 1);
    REQUIRE(bank_conflict_degree(stride1_words(1000), 32) == 1);
    // Stride-1 also works for any power-of-two num_banks >= WARP_SIZE; for
    // num_banks < WARP_SIZE stride-1 already creates conflicts, so skip that
    // case here (the k-way test covers it).
}

TEST_CASE("bank_conflict_degree: stride-num_banks -> WARP_SIZE-way conflict",
          "[shared_memory]") {
    // Plan: "all-lanes-same-bank-distinct-words access returns WARP_SIZE."
    // With num_banks==32: every lane reads word (i*32), all in bank 0, all
    // distinct -> 32 cycles.
    REQUIRE(bank_conflict_degree(all_one_bank_distinct(32), 32) == WARP_SIZE);
    REQUIRE(bank_conflict_degree(all_one_bank_distinct(16), 16) == WARP_SIZE);
    REQUIRE(bank_conflict_degree(all_one_bank_distinct(4), 4) == WARP_SIZE);
}

TEST_CASE("bank_conflict_degree: k-way conflict for k in {2,4,8,16,32}",
          "[shared_memory]") {
    // k-way conflict generator constructs (WARP_SIZE/k) groups of k lanes
    // each, every group with k distinct words mapping to one bank. The worst-
    // case bank requires k cycles -> degree == k.
    for (uint32_t k : {2u, 4u, 8u, 16u, 32u}) {
        const uint32_t deg = bank_conflict_degree(k_way_conflict(k, 32), 32);
        REQUIRE(deg == k);
    }
}

TEST_CASE("bank_conflict_degree: broadcast merge happens BEFORE bank residual count",
          "[shared_memory]") {
    // Mixed broadcast + conflict, adversarial against an implementation that
    // counts distinct lanes per bank instead of distinct words per bank.
    //
    // Construction: lanes 0..15 all read word 0 (bank 0), lanes 16..31 read
    // words {32, 64, 96, ..., 16*32} (each word in bank 0, distinct from each
    // other and from word 0). 1 broadcast word (word 0) + 16 distinct words
    // (16, 32, ..., 512), ALL in bank 0.
    //
    // Correct count: 1 + 16 = 17 distinct words on bank 0 -> degree 17.
    // A naive "lanes per bank" count would give 32 (all 32 lanes touch bank 0).
    // A naive "distinct words ignoring broadcast on bank" would still give 17
    // here so the more adversarial case is below.
    std::array<uint32_t, WARP_SIZE> a{};
    for (uint32_t i = 0; i < 16; ++i) a[i] = 0;                   // bank 0, word 0
    for (uint32_t i = 16; i < 32; ++i) a[i] = ((i - 15) * 32) << 2;  // bank 0, distinct words 32..512
    REQUIRE(bank_conflict_degree(a, 32) == 17);

    // Adversarial against an impl that merges broadcasts only WITHIN a bank's
    // leader pass: spread the SAME word's lanes across DIFFERENT lanes in a
    // way that still merges. With all lanes 0..31 reading word 5 except lane
    // 7 which reads word 5 + 32 (different word, same bank 5):
    //   word 5 (broadcast 31 lanes) + word 37 (1 lane) -> 2 distinct words on
    //   bank 5 -> degree 2.
    std::array<uint32_t, WARP_SIZE> b{};
    b.fill(5u << 2);
    b[7] = (5u + 32u) << 2;
    REQUIRE(bank_conflict_degree(b, 32) == 2);
}

TEST_CASE("bank_conflict_degree: bank index uses (byte_addr >> 2) & (num_banks-1)",
          "[shared_memory]") {
    // Claim 13: the low 2 bits of the byte address are masked at the bank
    // mapping (4-byte aligned). Addresses differing only in the low 2 bits
    // must map to the SAME bank/word and therefore broadcast-merge.
    std::array<uint32_t, WARP_SIZE> a{};
    for (uint32_t i = 0; i < WARP_SIZE; ++i) a[i] = (8u << 2) + (i & 0x3);
    // All lanes read word 8 (the low 2 bits are ignored). -> 1 cycle.
    REQUIRE(bank_conflict_degree(a, 32) == 1);
}

TEST_CASE("bank_conflict_degree: degree is in [1, WARP_SIZE]", "[shared_memory]") {
    // Post-condition asserted by SharedMemoryUnit. Stress with a few extra
    // shapes including a single residual lane (degree 1) and a 32-way mix.
    std::array<uint32_t, WARP_SIZE> single{};
    single[3] = 17u << 2;  // 31 lanes read word 0 (broadcast), lane 3 reads word 17 (different bank)
    // 31 lanes word 0 (broadcast) merge; lane 3 word 17 (bank 17) -> max bank
    // load = 1 (bank 0 has one distinct word, bank 17 has one). Degree 1.
    REQUIRE(bank_conflict_degree(single, 32) == 1);
    // A degree-2 case: 16 lanes read word 0, 16 lanes read word 32 (both bank 0,
    // distinct words). -> degree 2.
    std::array<uint32_t, WARP_SIZE> twoway{};
    for (uint32_t i = 0; i < 16; ++i) twoway[i] = 0;
    for (uint32_t i = 16; i < 32; ++i) twoway[i] = 32u << 2;
    REQUIRE(bank_conflict_degree(twoway, 32) == 2);
}

// ---------------------------------------------------------------------------
// SharedMemoryUnit occupancy tests (claims 1, 11, 12).
// ---------------------------------------------------------------------------

namespace {

// Stand up a SharedMemoryUnit + shared_mem_fifo_ directly, with ldst_ = null
// (so the unit reads the FIFO via its own back-pointer). Push one entry into
// the FIFO, run evaluate/commit until the unit pops it, then return the
// committed cycles_remaining.
struct ShUnitFixture {
    Stats stats;
    RegFifo<AddrGenFIFOEntry> fifo;
    SharedMemoryUnit unit;

    ShUnitFixture(uint32_t banks = kDefaultBanks,
                  uint32_t bram_lat = kDefaultBramLatency)
        : unit(banks, bram_lat, stats) {
        unit.set_shared_mem_fifo(&fifo);
        // ldst_ stays null - direct FIFO path.
        // wb_arbiter_ stays null - no writeback stall self-gate.
    }

    // Stage a push onto the cross-stage FIFO and commit it so the unit's
    // committed-read sees the entry next evaluate.
    void push(const AddrGenFIFOEntry& e) {
        fifo.stage_push(e);
        fifo.commit();
    }

    // Run one tick of the unit + FIFO commit; mirrors the production
    // back-to-front evaluate sweep + cross-stage FIFO commit pass.
    void tick() {
        unit.seed_next();
        unit.evaluate();
        unit.commit();
        fifo.commit();
    }
};

}  // namespace

TEST_CASE("SharedMemoryUnit: SHLD occupancy = bram_latency + degree (degree 1)",
          "[shared_memory][timing]") {
    // Claim 1 / 3: a conflict-free (broadcast) SHLD spends bram_latency + 1
    // cycles in the unit. Default bram_latency = 1 -> 2 cycles total before
    // current_has_result() becomes true. Result must NOT appear earlier.
    ShUnitFixture f;
    f.push(make_shared_entry(0, /*rd=*/5, /*is_load=*/true,
                             all_same_word(7)));

    // Tick 1: idle -> pop FIFO entry, arm cycles_remaining_ = 1 + 1 = 2.
    f.tick();
    REQUIRE(f.unit.busy());
    REQUIRE(f.unit.current_cycles_remaining() == 2);
    REQUIRE_FALSE(f.unit.current_has_result());

    // Tick 2: cycles_remaining_ 2 -> 1; result not yet ready.
    f.tick();
    REQUIRE(f.unit.busy());
    REQUIRE(f.unit.current_cycles_remaining() == 1);
    REQUIRE_FALSE(f.unit.current_has_result());

    // Tick 3: cycles_remaining_ 1 -> 0; on the SAME evaluate the result
    // buffer is populated. After commit, current_has_result() is true.
    f.tick();
    REQUIRE(f.unit.busy());
    REQUIRE(f.unit.current_cycles_remaining() == 0);
    REQUIRE(f.unit.current_has_result());
}

TEST_CASE("SharedMemoryUnit: SHLD occupancy = bram_latency + degree, varied degrees",
          "[shared_memory][timing]") {
    // Claim 1: every (k,bram_latency) combination must produce the same number
    // of evaluate/commit cycles. The result must NOT surface earlier
    // (negative-space assertion).
    struct Case { uint32_t degree; uint32_t bram_lat; };
    std::array<Case, 6> cases = {Case{1, 1}, Case{2, 1}, Case{4, 1},
                                  Case{8, 1}, Case{16, 1}, Case{32, 1}};

    for (const auto& c : cases) {
        SECTION(std::string("degree=") + std::to_string(c.degree)) {
            ShUnitFixture f(kDefaultBanks, c.bram_lat);
            auto addrs = (c.degree == 1) ? stride1_words()
                                          : k_way_conflict(c.degree, kDefaultBanks);
            f.push(make_shared_entry(0, /*rd=*/5, /*is_load=*/true, addrs));

            // Tick 1: pop; arm cycles_remaining_ = bram_lat + degree.
            f.tick();
            REQUIRE(f.unit.busy());
            REQUIRE(f.unit.current_cycles_remaining() == c.bram_lat + c.degree);

            // Negative-space: result must NOT appear before total elapsed
            // cycles == bram_lat + degree drain ticks (one decrement per tick).
            // After Tick 1 the count is set; we need `bram_lat + degree` further
            // ticks to drain from `bram_lat + degree` to 0; the result buffer
            // is populated on the same tick that drains the count to 0.
            const uint32_t drain = c.bram_lat + c.degree;
            for (uint32_t i = 0; i < drain - 1; ++i) {
                REQUIRE_FALSE(f.unit.current_has_result());
                f.tick();
            }
            // One more drain tick: cycles_remaining was 1 -> 0; result populated.
            REQUIRE_FALSE(f.unit.current_has_result());
            f.tick();
            REQUIRE(f.unit.busy());
            REQUIRE(f.unit.current_cycles_remaining() == 0);
            REQUIRE(f.unit.current_has_result());
        }
    }
}

TEST_CASE("SharedMemoryUnit: SHLD occupancy with non-default bram_latency",
          "[shared_memory][timing]") {
    // Claim 1: bram_latency_cycles is additive, not redundant. Compare
    // bram_lat==1 vs bram_lat==4 with the same degree -> 3 extra cycles.
    ShUnitFixture f1(kDefaultBanks, /*bram_lat=*/1);
    ShUnitFixture f4(kDefaultBanks, /*bram_lat=*/4);
    f1.push(make_shared_entry(0, 5, true, stride1_words()));
    f4.push(make_shared_entry(0, 5, true, stride1_words()));

    f1.tick();
    f4.tick();
    REQUIRE(f1.unit.current_cycles_remaining() == 2);  // 1 + 1
    REQUIRE(f4.unit.current_cycles_remaining() == 5);  // 4 + 1
}

TEST_CASE("SharedMemoryUnit: SHST occupies cycles then frees, no writeback",
          "[shared_memory][timing]") {
    // Plan: "for a store, just occupies the cycles then releases." A SHST
    // never presents a writeback even after the cycle countdown elapses.
    ShUnitFixture f;
    f.push(make_shared_entry(0, /*rd=*/0, /*is_load=*/false,
                             stride1_words()));

    f.tick();  // pop
    REQUIRE(f.unit.busy());
    REQUIRE(f.unit.current_cycles_remaining() == 2);  // bram_lat 1 + deg 1
    REQUIRE_FALSE(f.unit.current_has_result());

    f.tick();  // count down
    REQUIRE(f.unit.busy());
    REQUIRE(f.unit.current_cycles_remaining() == 1);
    REQUIRE_FALSE(f.unit.current_has_result());

    f.tick();  // drain completes; busy released same cycle (no held result)
    REQUIRE_FALSE(f.unit.busy());
    REQUIRE_FALSE(f.unit.current_has_result());
}

// ---------------------------------------------------------------------------
// Stats / histogram tests (claim 11).
// ---------------------------------------------------------------------------

TEST_CASE("SharedMemoryUnit: shared_mem_loads / stores increment exactly per access at pop",
          "[shared_memory][stats]") {
    ShUnitFixture f;

    // Push a SHLD; pop -> shared_mem_loads = 1, shared_mem_stores = 0.
    f.push(make_shared_entry(0, 5, /*is_load=*/true, stride1_words()));
    f.tick();
    REQUIRE(f.stats.shared_mem_loads == 1);
    REQUIRE(f.stats.shared_mem_stores == 0);

    // Drain the first load: bram_lat 1 + deg 1 = 2 cycles to result, then
    // arbiter would consume - but we don't have one. Manually drive
    // next_release_ by calling consume_result() and tick.
    while (!f.unit.current_has_result()) {
        f.tick();
    }
    // Pull the result so the unit releases its slot.
    (void)f.unit.consume_result();
    f.tick();
    REQUIRE_FALSE(f.unit.busy());

    // Push a SHST; pop -> shared_mem_loads still 1, shared_mem_stores = 1.
    f.push(make_shared_entry(0, 0, /*is_load=*/false, stride1_words()));
    f.tick();
    REQUIRE(f.stats.shared_mem_loads == 1);
    REQUIRE(f.stats.shared_mem_stores == 1);
}

TEST_CASE("SharedMemoryUnit: shared_mem_bank_conflicts = sigma(degree - 1)",
          "[shared_memory][stats]") {
    // Claim 11: shared_mem_bank_conflicts accumulates EXTRA cycles per access
    // (degree - 1), so a conflict-free access adds 0 and a 32-way adds 31.
    ShUnitFixture f;

    // Access 1: degree 1 -> +0.
    f.push(make_shared_entry(0, 5, true, stride1_words()));
    f.tick();
    REQUIRE(f.stats.shared_mem_bank_conflicts == 0);
    // Drain so the next push can pop.
    while (!f.unit.current_has_result()) f.tick();
    (void)f.unit.consume_result();
    f.tick();

    // Access 2: degree 4 -> +3 (cumulative 3).
    f.push(make_shared_entry(0, 5, true, k_way_conflict(4, kDefaultBanks)));
    f.tick();
    REQUIRE(f.stats.shared_mem_bank_conflicts == 3);
    while (!f.unit.current_has_result()) f.tick();
    (void)f.unit.consume_result();
    f.tick();

    // Access 3: degree 32 -> +31 (cumulative 34).
    f.push(make_shared_entry(0, 5, true, all_one_bank_distinct(kDefaultBanks)));
    f.tick();
    REQUIRE(f.stats.shared_mem_bank_conflicts == 3 + 31);
}

TEST_CASE("SharedMemoryUnit: shared_mem_conflict_histogram[degree - 1] increments",
          "[shared_memory][stats]") {
    // Claim 11: histogram index is degree - 1. degree 1 -> bucket[0];
    // degree 32 -> bucket[31]. Mirrors unique_lines_histogram shape.
    ShUnitFixture f;

    // degree 1.
    f.push(make_shared_entry(0, 5, true, stride1_words()));
    f.tick();
    REQUIRE(f.stats.shared_mem_conflict_histogram[0] == 1);
    while (!f.unit.current_has_result()) f.tick();
    (void)f.unit.consume_result();
    f.tick();

    // degree 8 -> bucket[7].
    f.push(make_shared_entry(0, 5, true, k_way_conflict(8, kDefaultBanks)));
    f.tick();
    REQUIRE(f.stats.shared_mem_conflict_histogram[7] == 1);
    while (!f.unit.current_has_result()) f.tick();
    (void)f.unit.consume_result();
    f.tick();

    // degree 32 -> bucket[31].
    f.push(make_shared_entry(0, 5, true, all_one_bank_distinct(kDefaultBanks)));
    f.tick();
    REQUIRE(f.stats.shared_mem_conflict_histogram[31] == 1);

    // No other buckets touched.
    for (uint32_t i = 0; i < WARP_SIZE; ++i) {
        if (i == 0 || i == 7 || i == 31) continue;
        REQUIRE(f.stats.shared_mem_conflict_histogram[i] == 0);
    }
}

// ---------------------------------------------------------------------------
// x0-destined SHLD: drain to completion, NO writeback (claim 12).
// ---------------------------------------------------------------------------

TEST_CASE("SharedMemoryUnit: x0-destined SHLD drained, dropped without writeback",
          "[shared_memory][timing]") {
    // Claim 12: a SHLD with dest_reg == 0 executes the full drain (the access
    // still occurs on the BRAM, the stats still increment) but does NOT
    // present a result to the arbiter, and loads_dropped_x0 increments.
    ShUnitFixture f;
    f.push(make_shared_entry(0, /*rd=*/0, /*is_load=*/true,
                             stride1_words()));

    f.tick();  // pop: shared_mem_loads + 1, cycles_remaining_ = 2
    REQUIRE(f.stats.shared_mem_loads == 1);
    REQUIRE(f.stats.loads_dropped_x0 == 0);
    REQUIRE(f.unit.busy());
    REQUIRE(f.unit.current_cycles_remaining() == 2);

    f.tick();  // 2 -> 1
    REQUIRE_FALSE(f.unit.current_has_result());
    REQUIRE(f.stats.loads_dropped_x0 == 0);
    REQUIRE(f.unit.busy());

    // Drain completion cycle: cycles_remaining hits 0; x0 branch fires,
    // busy_ is freed immediately, loads_dropped_x0 increments, NO result.
    f.tick();
    REQUIRE(f.stats.loads_dropped_x0 == 1);
    REQUIRE_FALSE(f.unit.current_has_result());
    REQUIRE_FALSE(f.unit.busy());
    // The shared-mem load stat still counts (the access still executed).
    REQUIRE(f.stats.shared_mem_loads == 1);
}

TEST_CASE("SharedMemoryUnit: x0 SHLD with bank conflicts still drains full cycles",
          "[shared_memory][timing]") {
    // x0 drop is observed at completion, not at pop. A conflict-heavy x0 SHLD
    // must still occupy bram_latency + degree cycles before draining.
    ShUnitFixture f;
    f.push(make_shared_entry(0, /*rd=*/0, /*is_load=*/true,
                             all_one_bank_distinct(kDefaultBanks)));

    f.tick();  // pop; cycles_remaining_ = 1 + 32 = 33
    REQUIRE(f.unit.current_cycles_remaining() == 33);
    REQUIRE(f.stats.loads_dropped_x0 == 0);

    // Drive through 33 drain ticks; loads_dropped_x0 must NOT increment until
    // the final tick decrements cycles_remaining from 1 -> 0 and the x0 branch
    // fires. busy stays true across the entire window.
    for (uint32_t i = 0; i < 33; ++i) {
        REQUIRE(f.stats.loads_dropped_x0 == 0);
        REQUIRE(f.unit.busy());
        f.tick();
    }
    REQUIRE(f.stats.loads_dropped_x0 == 1);
    REQUIRE_FALSE(f.unit.busy());
    REQUIRE_FALSE(f.unit.current_has_result());
}

// ---------------------------------------------------------------------------
// Single in-flight discipline (claim 9): the unit holds the result until the
// arbiter consumes it; consume_result() is a pure read; the held buffer is
// not overwritten by re-evaluation while held.
// ---------------------------------------------------------------------------

TEST_CASE("SharedMemoryUnit: load result is held until consume_result()",
          "[shared_memory][timing]") {
    // Claim 9: SharedMemoryUnit holds 32-lane load result until arbiter
    // consumes; consume_result() is a pure read. A second tick after the
    // result becomes valid must NOT pop a new FIFO entry, and must NOT
    // overwrite the held result.
    ShUnitFixture f;
    f.push(make_shared_entry(0, 5, true, stride1_words()));
    // Also push a second entry to prove the unit doesn't drain it while
    // holding the first's result.
    f.push(make_shared_entry(0, 6, true, stride1_words()));

    // Tick 1: pop first entry, arm cycles_remaining_ = 2 (bram 1 + deg 1).
    // Tick 2: drain 2 -> 1.
    // Tick 3: drain 1 -> 0; SAME tick populates result_buffer_.
    f.tick();
    f.tick();
    f.tick();
    REQUIRE(f.unit.current_has_result());
    auto held = f.unit.consume_result();  // pure read; first entry still held
    REQUIRE(held.dest_reg == 5);

    // Without commit yet, the buffer still holds the same value (pure read).
    REQUIRE(f.unit.current_has_result());
    // Re-read produces the same entry (consume_result drives next_release_
    // again, but the held buffer is unchanged).
    auto held2 = f.unit.consume_result();
    REQUIRE(held2.dest_reg == 5);

    // Now commit + fifo.commit: the release wire fires, busy_ frees so a
    // NEXT-cycle pop becomes possible. (The next_release_ wire's commit
    // applies the clear of result_buffer_.)
    f.unit.commit();
    f.fifo.commit();
    REQUIRE_FALSE(f.unit.busy());
    REQUIRE_FALSE(f.unit.current_has_result());

    // Tick again - the unit pops the second entry and arms its countdown.
    f.tick();
    REQUIRE(f.unit.busy());
    REQUIRE(f.unit.current_cycles_remaining() == 2);
    REQUIRE(f.stats.shared_mem_loads == 2);
}
