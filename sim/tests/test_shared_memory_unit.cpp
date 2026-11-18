// Adversarial tests for the shared-memory (scratchpad) timing path.
//
// Spec oracle: resources/gpu_architectural_spec.md §5.7 (Shared Memory /
// Scratchpad: per-SM scope, 32-bank mapping, bank-conflict serialization,
// fixed BRAM latency, no sync), §2.4 (Shared Memory Access: encoding,
// word-only, GPR-only, byte-addressed).
//
// Every expected cycle below is derived BY HAND from the spec, not
// copied from simulator output. Each test binds to a specific timing claim
// (see the per-section comments) and is written so it would FAIL if the
// timing code were stubbed to 0 cycles, or the bank-conflict residual loop
// were replaced with `return 1`.
//
// Tested invariants:
//   * `bank_conflict_degree` purity: all-same-word -> 1; stride-1 distinct ->
//     1; stride-num_banks -> WARP_SIZE; k-way conflict for k in {2,4,8,16,32};
//     mixed broadcast + conflict (broadcast merge BEFORE bank-residual count).
//   * `smem_access_pattern` classification: one hand-built vector per class
//     (IDENTITY / XOR_PERM / BROADCAST / SEG_BROADCAST / ROW_PERM /
//     MULTI_ROW / CONFLICTED), class-precedence order, and active-mask
//     exclusion of stale inactive-lane addresses.
//   * `smem_fixed_mapping_fast_path` / `smem_distinct_word_count`: family
//     acceptance (identity / XOR / broadcast / forced-bit segment), the
//     load/store row asymmetry, out-of-family rejection (rotation,
//     row-straddling stride-1, degree-2), active-mask exclusion, and the
//     word-serial cost (broadcast merge, group merge, divergent mask).
//   * `SharedMemoryUnit` occupancy = bram_latency + the four-count service
//     charge (fast store PHASES, fast load PHASES + 1, slow store 2W + 2, slow
//     load 2W + 3); legacy charge = bram_latency + degree for degree in
//     {1,2,4,8,16,32}; result NOT visible before the last cycle; a pushed
//     entry pops at push + 2 at the earliest; the store path reads quiescent
//     one cycle after a store frees the unit.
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
#include "queued_writeback_source.h"

#include <array>
#include <cstdint>

using namespace gpu_sim;

namespace {

constexpr uint32_t kDefaultBanks = 32;
constexpr uint32_t kDefaultBramLatency = 1;

// Build a SHLD/SHST AddrGenFIFOEntry directly from a per-lane address vector.
// `is_load` selects SHLD vs SHST; `dest_reg` is the architectural rd (set to 0
// to model x0-destined SHLD drops). `active_mask` (spec §2.6) defaults to
// all-ones (uniform / non-divergent); callers testing the masked
// bank-conflict seed pass an explicit partial mask.
AddrGenFIFOEntry make_shared_entry(uint32_t warp_id, uint8_t dest_reg,
                                   bool is_load,
                                   const std::array<uint32_t, WARP_SIZE>& addrs,
                                   uint32_t active_mask = 0xFFFFFFFFu) {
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
    e.trace.active_mask = active_mask;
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
    // Lanes reading the SAME word are merged into one access (broadcast),
    // regardless of bank. All 32 lanes read word 7 -> only one word to service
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
    // An all-lanes-same-bank-distinct-words access returns WARP_SIZE.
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

// ---------------------------------------------------------------------------
// smem_access_pattern classification tests. The classifier is observation
// only (it feeds the shared_mem_pattern_loads/_stores histograms), but its
// classes are the vocabulary of the scratchpad datapath-cost analysis, so
// each class is pinned by a hand-built address vector and each boundary
// between classes by an adversarial near-miss.
// ---------------------------------------------------------------------------

TEST_CASE("smem_access_pattern: aligned stride-1 -> IDENTITY", "[shared_memory]") {
    using P = Stats::SmemAccessPattern;
    // word(l) = R*32 + l for any row R: one shared bank row, bank l serves
    // lane l. The dominant workload idiom (base + lane*4 at an aligned base).
    for (uint32_t row : {0u, 1u, 57u}) {
        std::array<uint32_t, WARP_SIZE> a{};
        for (uint32_t l = 0; l < WARP_SIZE; ++l) a[l] = (row * 32u + l) << 2;
        REQUIRE(smem_access_pattern(a, 32) == P::IDENTITY);
    }
}

TEST_CASE("smem_access_pattern: constant-XOR lane mapping -> XOR_PERM",
          "[shared_memory]") {
    using P = Stats::SmemAccessPattern;
    // word(l) = R*32 + (l ^ s): the butterfly-reduction idiom (s = power of
    // two) and the single-span tile-swizzle idiom (s = quad-granular key).
    for (uint32_t s : {1u, 2u, 4u, 8u, 16u, 12u, 28u}) {
        std::array<uint32_t, WARP_SIZE> a{};
        for (uint32_t l = 0; l < WARP_SIZE; ++l) a[l] = (96u + (l ^ s)) << 2;
        REQUIRE(smem_access_pattern(a, 32) == P::XOR_PERM);
    }
}

TEST_CASE("smem_access_pattern: one distinct word -> BROADCAST, whatever the mask",
          "[shared_memory]") {
    using P = Stats::SmemAccessPattern;
    std::array<uint32_t, WARP_SIZE> a{};
    a.fill(77u << 2);
    REQUIRE(smem_access_pattern(a, 32) == P::BROADCAST);
    // A single active lane accesses a single word: BROADCAST by precedence,
    // not IDENTITY -- there is no routing to do (the uniform scalar-store
    // idiom under divergence).
    std::array<uint32_t, WARP_SIZE> b{};
    b[3] = (64u + 3u) << 2;
    REQUIRE(smem_access_pattern(b, 32, 1u << 3) == P::BROADCAST);
}

TEST_CASE("smem_access_pattern: same-row duplicate words -> SEG_BROADCAST",
          "[shared_memory]") {
    using P = Stats::SmemAccessPattern;
    // Lane groups of 4 share a word; 8 distinct words, all in one bank row,
    // distinct banks (degree 1). Not XOR-mappable (duplicates), not a
    // broadcast (more than one word).
    std::array<uint32_t, WARP_SIZE> a{};
    for (uint32_t l = 0; l < WARP_SIZE; ++l) a[l] = (32u + (l >> 2) * 4u) << 2;
    REQUIRE(bank_conflict_degree(a, 32) == 1);
    REQUIRE(smem_access_pattern(a, 32) == P::SEG_BROADCAST);
}

TEST_CASE("smem_access_pattern: same-row non-XOR permutation -> ROW_PERM",
          "[shared_memory]") {
    using P = Stats::SmemAccessPattern;
    // Rotation by 1 is a bijection onto the banks (degree 1) but not a
    // constant-XOR mapping: adversarial against a classifier that only
    // checks lane 0's key. word(l) = R*32 + ((l + 1) & 31).
    std::array<uint32_t, WARP_SIZE> a{};
    for (uint32_t l = 0; l < WARP_SIZE; ++l) a[l] = (64u + ((l + 1u) & 31u)) << 2;
    REQUIRE(bank_conflict_degree(a, 32) == 1);
    REQUIRE(smem_access_pattern(a, 32) == P::ROW_PERM);
}

TEST_CASE("smem_access_pattern: row-straddling stride-1 -> MULTI_ROW",
          "[shared_memory]") {
    using P = Stats::SmemAccessPattern;
    // word(l) = 16 + l: still one word per bank (degree 1), but lanes 0..15
    // sit in bank row 0 and lanes 16..31 in bank row 1 -- a single shared
    // row address cannot serve it. Adversarial against classifying by
    // degree + bank-coverage alone.
    std::array<uint32_t, WARP_SIZE> a{};
    for (uint32_t l = 0; l < WARP_SIZE; ++l) a[l] = (16u + l) << 2;
    REQUIRE(bank_conflict_degree(a, 32) == 1);
    REQUIRE(smem_access_pattern(a, 32) == P::MULTI_ROW);
}

TEST_CASE("smem_access_pattern: degree >= 2 -> CONFLICTED, before any shape test",
          "[shared_memory]") {
    using P = Stats::SmemAccessPattern;
    // The mlp repack idiom: 2-way bank conflict. Precedence: CONFLICTED wins
    // even though the addresses have other structure.
    REQUIRE(smem_access_pattern(k_way_conflict(2, 32), 32) == P::CONFLICTED);
    REQUIRE(smem_access_pattern(all_one_bank_distinct(32), 32) == P::CONFLICTED);
}

TEST_CASE("smem_access_pattern: inactive lanes' stale addresses are excluded",
          "[shared_memory]") {
    using P = Stats::SmemAccessPattern;
    // Active lanes 0..15 are aligned stride-1 (identity); inactive lanes
    // 16..31 carry stale addresses that would classify as CONFLICTED if
    // counted (all in bank 0, distinct rows). Mirrors bank_conflict_degree's
    // active-mask contract (spec sec 2.6).
    std::array<uint32_t, WARP_SIZE> a{};
    for (uint32_t l = 0; l < 16; ++l) a[l] = l << 2;
    for (uint32_t l = 16; l < WARP_SIZE; ++l) a[l] = (l * 32u) << 2;
    REQUIRE(smem_access_pattern(a, 32, 0x0000FFFFu) == P::IDENTITY);
    REQUIRE(smem_access_pattern(a, 32) == P::CONFLICTED);
}

// ---------------------------------------------------------------------------
// smem_fixed_mapping_fast_path / smem_distinct_word_count tests. The
// predicate gates the fixed bank->slot charge (config
// shared_mem_fixed_mapping); each acceptance below is a hand-built vector in
// the per-bit XOR/force family, each rejection an adversarial near-miss, and
// the load/store asymmetry (loads row-uniform, stores bijective-or-row-
// uniform) is pinned by the same vector queried both ways.
// ---------------------------------------------------------------------------

TEST_CASE("smem_fixed_mapping_fast_path: family patterns are fast",
          "[shared_memory]") {
    // Identity, XOR, broadcast, and in-family segment broadcast -- one
    // shared bank row each -- are fast in both directions.
    std::array<uint32_t, WARP_SIZE> identity{}, xorperm{}, bcast{}, seg{};
    for (uint32_t l = 0; l < WARP_SIZE; ++l) {
        identity[l] = (64u + l) << 2;
        xorperm[l] = (64u + (l ^ 5u)) << 2;
        bcast[l] = 77u << 2;
        seg[l] = (32u + (l & ~3u)) << 2;  // bank bits 1:0 forced, 4:2 pass
    }
    for (bool is_load : {true, false}) {
        REQUIRE(smem_fixed_mapping_fast_path(identity, 32, 0xFFFFFFFFu, is_load));
        REQUIRE(smem_fixed_mapping_fast_path(xorperm, 32, 0xFFFFFFFFu, is_load));
        REQUIRE(smem_fixed_mapping_fast_path(bcast, 32, 0xFFFFFFFFu, is_load));
        REQUIRE(smem_fixed_mapping_fast_path(seg, 32, 0xFFFFFFFFu, is_load));
    }
}

TEST_CASE("smem_fixed_mapping_fast_path: load/store row asymmetry",
          "[shared_memory]") {
    // Identity bank mapping with rows differing per lane: the write network
    // carries per-lane row bits, the read side drives ONE shared row -- so
    // the same access is fast as a store and slow as a load.
    std::array<uint32_t, WARP_SIZE> a{};
    for (uint32_t l = 0; l < WARP_SIZE; ++l) a[l] = ((l & 1u) * 32u + l) << 2;
    REQUIRE(smem_fixed_mapping_fast_path(a, 32, 0xFFFFFFFFu, false));
    REQUIRE_FALSE(smem_fixed_mapping_fast_path(a, 32, 0xFFFFFFFFu, true));
}

TEST_CASE("smem_fixed_mapping_fast_path: force-bit multi-row store is slow",
          "[shared_memory]") {
    // Degree 1 alone does not make a store fast. Bank bit 4 forced to 0
    // (lanes l and l+16 collide) with each collision pair sharing its word,
    // and rows differing across pairs: routable, conflict degree 1 -- but
    // neither bijective (t disagrees on bit 4) nor row-uniform, so the store
    // takes the word-serial path. Accepting it would need a collision-group
    // row compare in the detector; the predicate deliberately excludes it.
    std::array<uint32_t, WARP_SIZE> a{};
    for (uint32_t l = 0; l < WARP_SIZE; ++l)
        a[l] = ((l & 1u) * 32u + (l & 15u)) << 2;
    REQUIRE(bank_conflict_degree(a, 32) == 1);
    REQUIRE_FALSE(smem_fixed_mapping_fast_path(a, 32, 0xFFFFFFFFu, false));
    REQUIRE_FALSE(smem_fixed_mapping_fast_path(a, 32, 0xFFFFFFFFu, true));
}

TEST_CASE("smem_fixed_mapping_fast_path: out-of-family patterns are slow",
          "[shared_memory]") {
    // Rotation by 1: a same-row bijection, but bank(l) = (l+1) & 31 is
    // neither a constant XOR of l nor bit-forced -- bit 0 disagrees on both
    // t and bank across lanes. Slow in both directions.
    std::array<uint32_t, WARP_SIZE> rot{};
    for (uint32_t l = 0; l < WARP_SIZE; ++l) rot[l] = (64u + ((l + 1u) & 31u)) << 2;
    REQUIRE_FALSE(smem_fixed_mapping_fast_path(rot, 32, 0xFFFFFFFFu, true));
    REQUIRE_FALSE(smem_fixed_mapping_fast_path(rot, 32, 0xFFFFFFFFu, false));
    // Row-straddling stride-1 at a single-bit offset (word = 16 + l) is NOT
    // a rotation: 16 + l carries nowhere below bit 4, so bank(l) = l ^ 16 --
    // in-family. The row straddle makes it slow as a LOAD (one shared row)
    // but fast as a STORE (the write network carries per-lane rows).
    std::array<uint32_t, WARP_SIZE> straddle{};
    for (uint32_t l = 0; l < WARP_SIZE; ++l) straddle[l] = (16u + l) << 2;
    REQUIRE_FALSE(smem_fixed_mapping_fast_path(straddle, 32, 0xFFFFFFFFu, true));
    REQUIRE(smem_fixed_mapping_fast_path(straddle, 32, 0xFFFFFFFFu, false));
    // A carry-producing offset (word = 8 + l) IS a genuine rotation on the
    // bank index (l = 7 -> bank 15 = 7 ^ 8, but l = 8 -> bank 16 != 8 ^ 8):
    // out-of-family, slow in both directions.
    std::array<uint32_t, WARP_SIZE> rot8{};
    for (uint32_t l = 0; l < WARP_SIZE; ++l) rot8[l] = (8u + l) << 2;
    REQUIRE_FALSE(smem_fixed_mapping_fast_path(rot8, 32, 0xFFFFFFFFu, true));
    REQUIRE_FALSE(smem_fixed_mapping_fast_path(rot8, 32, 0xFFFFFFFFu, false));
    // Two distinct words in one bank (degree 2): in-family bank bits cannot
    // save it -- a store needs degree 1, a load needs one row.
    std::array<uint32_t, WARP_SIZE> conflict{};
    conflict.fill(5u << 2);
    conflict[7] = (5u + 32u) << 2;
    REQUIRE_FALSE(smem_fixed_mapping_fast_path(conflict, 32, 0xFFFFFFFFu, true));
    REQUIRE_FALSE(smem_fixed_mapping_fast_path(conflict, 32, 0xFFFFFFFFu, false));
}

TEST_CASE("smem_fixed_mapping_fast_path: inactive lanes are excluded",
          "[shared_memory]") {
    // Active lanes 0..15 identity in one row; inactive lanes carry stale
    // out-of-family addresses. Fast under the mask, slow with all lanes.
    std::array<uint32_t, WARP_SIZE> a{};
    for (uint32_t l = 0; l < 16; ++l) a[l] = l << 2;
    for (uint32_t l = 16; l < WARP_SIZE; ++l) a[l] = (l * 32u) << 2;
    REQUIRE(smem_fixed_mapping_fast_path(a, 32, 0x0000FFFFu, true));
    REQUIRE_FALSE(smem_fixed_mapping_fast_path(a, 32, 0xFFFFFFFFu, true));
}

TEST_CASE("smem_distinct_word_count: broadcast merge sets the serial cost",
          "[shared_memory]") {
    // All-same-word -> 1; stride-1 -> 32; 4-lane groups sharing words -> 8;
    // a divergent access counts only its active lanes.
    std::array<uint32_t, WARP_SIZE> bcast{}, stride1{}, groups{};
    bcast.fill(9u << 2);
    for (uint32_t l = 0; l < WARP_SIZE; ++l) {
        stride1[l] = l << 2;
        groups[l] = (32u + (l & ~3u)) << 2;
    }
    REQUIRE(smem_distinct_word_count(bcast, 32) == 1);
    REQUIRE(smem_distinct_word_count(stride1, 32) == WARP_SIZE);
    REQUIRE(smem_distinct_word_count(groups, 32) == 8);
    REQUIRE(smem_distinct_word_count(stride1, 32, 0x000000FFu) == 8);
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
// Warp-divergence tests: masked bank-conflict seed (spec §5.7 --
// "an inactive lane carries a stale address and is excluded from the
// residual set entirely -- it contributes no word to any bank and cannot
// inflate the conflict degree"). Note: bank_conflict_degree asserts
// active_mask != 0 (the functional model guarantees this for any executing
// instruction, §2.6) -- a zero-mask call is therefore an unrepresentable
// input for this unit and is deliberately NOT exercised here.
// ---------------------------------------------------------------------------

TEST_CASE("bank_conflict_degree: a partial mask ignores inactive lanes' "
          "conflicting addresses (broadcast under mask vs conflict under full)",
          "[shared_memory][divergence]") {
    // Reuses the "broadcast merge happens BEFORE bank residual count" array
    // from above: lanes 0..15 all read word 0 (bank 0); lanes 16..31 read
    // DISTINCT words 32,64,...,512 (also bank 0). Under the FULL mask this
    // is 17 distinct words on bank 0 (1 broadcast + 16 distinct) -> degree 17.
    std::array<uint32_t, WARP_SIZE> a{};
    for (uint32_t i = 0; i < 16; ++i) a[i] = 0;
    for (uint32_t i = 16; i < 32; ++i) a[i] = ((i - 15) * 32) << 2;

    // Under a mask that keeps ONLY the broadcast half (lanes 0-15, all
    // reading word 0), the conflicting lanes 16-31 are excluded at the
    // source entirely -- they contribute no word to bank 0 -- so the degree
    // collapses to 1.
    constexpr uint32_t BROADCAST_MASK = 0x0000FFFFu; // lanes 0-15
    REQUIRE(bank_conflict_degree(a, 32, BROADCAST_MASK) == 1);

    // Contrast: the SAME addresses under the full mask still give 17 -- the
    // masked result above is genuinely mask-driven, not a property of the
    // address pattern alone (would-fail-if-stubbed: an implementation that
    // ignored active_mask would read 17 for the masked call too).
    REQUIRE(bank_conflict_degree(a, 32, 0xFFFFFFFFu) == 17);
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
                  uint32_t bram_lat = kDefaultBramLatency,
                  bool fixed_mapping = true)
        : unit(banks, bram_lat, stats, /*dual_port=*/true, fixed_mapping) {
        unit.set_shared_mem_fifo(&fifo);
        // ldst_ stays null - direct FIFO path.
        // The unit holds no writeback-arbiter back-pointer (it is exempt from
        // the writeback-stall freeze); the fixture drives it standalone.
    }

    // Stage a push onto the cross-stage FIFO and commit it so the unit's
    // committed-read sees the entry next evaluate. That next evaluate is the
    // entry's HEAD-VISIBLE cycle (push + 1), on which the unit does not pop:
    // spec §5.7 admits an entry at push + 2 at the earliest.
    void push(const AddrGenFIFOEntry& e) {
        fifo.stage_push(e);
        fifo.commit();
    }

    // push() plus the head-visible cycle, so the caller's next tick() is the
    // entry's earliest pop cycle. For an IDLE unit only: the tick advances
    // any in-flight access too.
    void push_armed(const AddrGenFIFOEntry& e) {
        push(e);
        tick();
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

TEST_CASE("SharedMemoryUnit: fast SHLD occupancy = bram_latency + PHASES + 1 "
          "(one phase at 32 banks, plus the read network's cut)",
          "[shared_memory][timing]") {
    // Claim (spec §5.7 four service counts): a broadcast SHLD is fast, so it
    // spends bram_latency + (WARP_SIZE/banks + 1) cycles in the unit -- one
    // service cycle per lane phase (1 at 32 banks) plus the read network's
    // pipeline cut that every LOAD pays. Default bram_latency = 1 -> 3 cycles
    // before current_has_result() becomes true. Result must NOT appear
    // earlier.
    ShUnitFixture f;
    f.push(make_shared_entry(0, /*rd=*/5, /*is_load=*/true,
                             all_same_word(7)));

    // Tick 1: head visible (push + 1) -- the admission rule holds the pop.
    f.tick();
    REQUIRE_FALSE(f.unit.busy());
    REQUIRE(f.fifo.current_size() == 1);

    // Tick 2: idle -> pop FIFO entry, arm cycles_remaining_ = 1 + 2 = 3.
    f.tick();
    REQUIRE(f.unit.busy());
    REQUIRE(f.unit.current_cycles_remaining() == 3);
    REQUIRE_FALSE(f.unit.current_has_result());

    // Tick 3: cycles_remaining_ 3 -> 2; result not yet ready.
    f.tick();
    REQUIRE(f.unit.busy());
    REQUIRE(f.unit.current_cycles_remaining() == 2);
    REQUIRE_FALSE(f.unit.current_has_result());

    // Tick 4: 2 -> 1; the banks have presented, the routed word is still in
    // the read network's cut.
    f.tick();
    REQUIRE(f.unit.busy());
    REQUIRE(f.unit.current_cycles_remaining() == 1);
    REQUIRE_FALSE(f.unit.current_has_result());

    // Tick 5: cycles_remaining_ 1 -> 0; on the SAME evaluate the result
    // buffer is populated. After commit, current_has_result() is true.
    f.tick();
    REQUIRE(f.unit.busy());
    REQUIRE(f.unit.current_cycles_remaining() == 0);
    REQUIRE(f.unit.current_has_result());
}

TEST_CASE("SharedMemoryUnit: SHLD occupancy = bram_latency + degree, varied degrees",
          "[shared_memory][timing]") {
    // Claim 1, LEGACY conflict-degree charge (shared_mem_fixed_mapping =
    // false, the A/B comparison model): every (k,bram_latency) combination
    // must produce the same number of evaluate/commit cycles. The result must
    // NOT surface earlier (negative-space assertion). Under the default
    // fixed-mapping charge a multi-bank conflict pattern would instead drain
    // word-serially at its distinct-word count.
    struct Case { uint32_t degree; uint32_t bram_lat; };
    std::array<Case, 6> cases = {Case{1, 1}, Case{2, 1}, Case{4, 1},
                                  Case{8, 1}, Case{16, 1}, Case{32, 1}};

    for (const auto& c : cases) {
        SECTION(std::string("degree=") + std::to_string(c.degree)) {
            ShUnitFixture f(kDefaultBanks, c.bram_lat, /*fixed_mapping=*/false);
            auto addrs = (c.degree == 1) ? stride1_words()
                                          : k_way_conflict(c.degree, kDefaultBanks);
            f.push_armed(make_shared_entry(0, /*rd=*/5, /*is_load=*/true, addrs));

            // Tick 1 (push + 2): pop; arm cycles_remaining_ = bram_lat + degree.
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
    // bram_lat==1 vs bram_lat==4 with the same fast-load service count (one
    // phase + the read cut = 2 at 32 banks) -> 3 extra cycles.
    ShUnitFixture f1(kDefaultBanks, /*bram_lat=*/1);
    ShUnitFixture f4(kDefaultBanks, /*bram_lat=*/4);
    f1.push_armed(make_shared_entry(0, 5, true, stride1_words()));
    f4.push_armed(make_shared_entry(0, 5, true, stride1_words()));

    f1.tick();
    f4.tick();
    REQUIRE(f1.unit.current_cycles_remaining() == 3);  // 1 + 2
    REQUIRE(f4.unit.current_cycles_remaining() == 6);  // 4 + 2
}

TEST_CASE("SharedMemoryUnit: cycles_remaining / drain latency reflects the "
          "masked conflict degree, not the full-mask degree",
          "[shared_memory][timing][divergence]") {
    // Same broadcast-vs-conflict address array used by the
    // bank_conflict_degree masked-mask test above: masked (lanes 0-15 only)
    // -> degree 1; full mask -> degree 17.
    std::array<uint32_t, WARP_SIZE> a{};
    for (uint32_t i = 0; i < 16; ++i) a[i] = 0;
    for (uint32_t i = 16; i < 32; ++i) a[i] = ((i - 15) * 32) << 2;
    constexpr uint32_t BROADCAST_MASK = 0x0000FFFFu;

    // Masked case: a broadcast over the active lanes is a FAST load ->
    // cycles_remaining = bram_lat(1) + (1 phase + read cut) = 3. A
    // would-fail-if-stubbed check: if the unit still seeded the detector
    // with the full mask, this would read 38 instead.
    {
        ShUnitFixture f;
        f.push_armed(make_shared_entry(0, /*rd=*/5, /*is_load=*/true, a, BROADCAST_MASK));
        f.tick();
        REQUIRE(f.unit.busy());
        REQUIRE(f.unit.current_cycles_remaining() == 3);
    }
    // Contrast, full mask: rows differ within the phase, so the load is
    // word-serial over its 17 distinct words -> slow load 2*17 + 3 = 37
    // service cycles; cycles_remaining = 1 + 37 = 38.
    {
        ShUnitFixture f;
        f.push_armed(make_shared_entry(0, /*rd=*/5, /*is_load=*/true, a, 0xFFFFFFFFu));
        f.tick();
        REQUIRE(f.unit.busy());
        REQUIRE(f.unit.current_cycles_remaining() == 38);
    }
}

TEST_CASE("SharedMemoryUnit: SHST occupies cycles then frees, no writeback",
          "[shared_memory][timing]") {
    // For a store, the unit just occupies the cycles then releases. A SHST
    // never presents a writeback even after the cycle countdown elapses. A
    // fast store pays no read cut: one phase at 32 banks -> 1 + 1 = 2.
    ShUnitFixture f;
    f.push_armed(make_shared_entry(0, /*rd=*/0, /*is_load=*/false,
                                   stride1_words()));

    f.tick();  // pop
    REQUIRE(f.unit.busy());
    REQUIRE(f.unit.current_cycles_remaining() == 2);  // bram_lat 1 + 1 phase
    REQUIRE_FALSE(f.unit.current_has_result());
    REQUIRE_FALSE(f.unit.current_store_path_quiescent());

    f.tick();  // count down
    REQUIRE(f.unit.busy());
    REQUIRE(f.unit.current_cycles_remaining() == 1);
    REQUIRE_FALSE(f.unit.current_has_result());

    f.tick();  // drain completes; busy released same cycle (no held result)
    REQUIRE_FALSE(f.unit.busy());
    REQUIRE_FALSE(f.unit.current_has_result());
    // The last presented record is still landing on the bank write ports
    // (spec §5.7): the store path reads quiescent only from the next cycle.
    REQUIRE_FALSE(f.unit.current_store_path_quiescent());
    f.tick();
    REQUIRE(f.unit.current_store_path_quiescent());
}

// ---------------------------------------------------------------------------
// Stats / histogram tests (claim 11).
// ---------------------------------------------------------------------------

TEST_CASE("SharedMemoryUnit: shared_mem_loads / stores increment exactly per access at pop",
          "[shared_memory][stats]") {
    ShUnitFixture f;

    // Push a SHLD; pop -> shared_mem_loads = 1, shared_mem_stores = 0.
    f.push_armed(make_shared_entry(0, 5, /*is_load=*/true, stride1_words()));
    f.tick();
    REQUIRE(f.stats.shared_mem_loads == 1);
    REQUIRE(f.stats.shared_mem_stores == 0);

    // Drain the first load: bram_lat 1 + (1 phase + read cut) = 3 cycles to
    // result, then arbiter would consume - but we don't have one. Manually
    // drive next_release_ by calling consume_result() and tick.
    while (!f.unit.current_has_result()) {
        f.tick();
    }
    // Pull the result so the unit releases its slot.
    (void)f.unit.consume_result();
    f.tick();
    REQUIRE_FALSE(f.unit.busy());

    // Push a SHST; pop -> shared_mem_loads still 1, shared_mem_stores = 1.
    f.push_armed(make_shared_entry(0, 0, /*is_load=*/false, stride1_words()));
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
    f.push_armed(make_shared_entry(0, 5, true, stride1_words()));
    f.tick();
    REQUIRE(f.stats.shared_mem_bank_conflicts == 0);
    // Drain so the next push can pop.
    while (!f.unit.current_has_result()) f.tick();
    (void)f.unit.consume_result();
    f.tick();

    // Access 2: degree 4 -> +3 (cumulative 3).
    f.push_armed(make_shared_entry(0, 5, true, k_way_conflict(4, kDefaultBanks)));
    f.tick();
    REQUIRE(f.stats.shared_mem_bank_conflicts == 3);
    while (!f.unit.current_has_result()) f.tick();
    (void)f.unit.consume_result();
    f.tick();

    // Access 3: degree 32 -> +31 (cumulative 34).
    f.push_armed(make_shared_entry(0, 5, true, all_one_bank_distinct(kDefaultBanks)));
    f.tick();
    REQUIRE(f.stats.shared_mem_bank_conflicts == 3 + 31);
}

TEST_CASE("SharedMemoryUnit: shared_mem_conflict_histogram[degree - 1] increments",
          "[shared_memory][stats]") {
    // Claim 11: histogram index is degree - 1. degree 1 -> bucket[0];
    // degree 32 -> bucket[31]. Mirrors unique_lines_histogram shape.
    ShUnitFixture f;

    // degree 1.
    f.push_armed(make_shared_entry(0, 5, true, stride1_words()));
    f.tick();
    REQUIRE(f.stats.shared_mem_conflict_histogram[0] == 1);
    while (!f.unit.current_has_result()) f.tick();
    (void)f.unit.consume_result();
    f.tick();

    // degree 8 -> bucket[7].
    f.push_armed(make_shared_entry(0, 5, true, k_way_conflict(8, kDefaultBanks)));
    f.tick();
    REQUIRE(f.stats.shared_mem_conflict_histogram[7] == 1);
    while (!f.unit.current_has_result()) f.tick();
    (void)f.unit.consume_result();
    f.tick();

    // degree 32 -> bucket[31].
    f.push_armed(make_shared_entry(0, 5, true, all_one_bank_distinct(kDefaultBanks)));
    f.tick();
    REQUIRE(f.stats.shared_mem_conflict_histogram[31] == 1);

    // No other buckets touched.
    for (uint32_t i = 0; i < WARP_SIZE; ++i) {
        if (i == 0 || i == 7 || i == 31) continue;
        REQUIRE(f.stats.shared_mem_conflict_histogram[i] == 0);
    }
}

TEST_CASE("SharedMemoryUnit: conflict histogram indexes the masked degree, "
          "not the full-mask degree", "[shared_memory][stats][divergence]") {
    // Claim: the histogram/degree/drain-latency are all derived from the
    // SAME masked bank_conflict_degree() call (spec §5.7's "single source of
    // truth" contract), so the histogram bucket must track the masked
    // degree, not what the full-mask degree would have been.
    std::array<uint32_t, WARP_SIZE> a{};
    for (uint32_t i = 0; i < 16; ++i) a[i] = 0;
    for (uint32_t i = 16; i < 32; ++i) a[i] = ((i - 15) * 32) << 2;
    constexpr uint32_t BROADCAST_MASK = 0x0000FFFFu;

    ShUnitFixture f;
    f.push_armed(make_shared_entry(0, /*rd=*/5, /*is_load=*/true, a, BROADCAST_MASK));
    f.tick(); // pop: degree computed and recorded at pop
    // Masked degree 1 -> bucket[0]; the full-mask degree (17 -> bucket[16])
    // must NOT have been touched.
    REQUIRE(f.stats.shared_mem_conflict_histogram[0] == 1);
    REQUIRE(f.stats.shared_mem_conflict_histogram[16] == 0);
    REQUIRE(f.stats.shared_mem_bank_conflicts == 0); // degree-1 contributes 0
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
    f.push_armed(make_shared_entry(0, /*rd=*/0, /*is_load=*/true,
                                   stride1_words()));

    f.tick();  // pop: shared_mem_loads + 1, cycles_remaining_ = 1 + (1 + 1) = 3
    REQUIRE(f.stats.shared_mem_loads == 1);
    REQUIRE(f.stats.loads_dropped_x0 == 0);
    REQUIRE(f.unit.busy());
    REQUIRE(f.unit.current_cycles_remaining() == 3);

    f.tick();  // 3 -> 2
    REQUIRE_FALSE(f.unit.current_has_result());
    REQUIRE(f.stats.loads_dropped_x0 == 0);
    REQUIRE(f.unit.busy());

    f.tick();  // 2 -> 1 (the read network's cut)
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
    // must still occupy its full word-serial drain before dropping: 32
    // distinct words -> slow load 2*32 + 3 = 67 service cycles, + 1 BRAM.
    ShUnitFixture f;
    f.push_armed(make_shared_entry(0, /*rd=*/0, /*is_load=*/true,
                                   all_one_bank_distinct(kDefaultBanks)));

    f.tick();  // pop; cycles_remaining_ = 1 + 67 = 68
    REQUIRE(f.unit.current_cycles_remaining() == 68);
    REQUIRE(f.stats.loads_dropped_x0 == 0);

    // Drive through 68 drain ticks; loads_dropped_x0 must NOT increment until
    // the final tick decrements cycles_remaining from 1 -> 0 and the x0 branch
    // fires. busy stays true across the entire window.
    for (uint32_t i = 0; i < 68; ++i) {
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

    // Tick 1: the head is visible for the first time -- no pop (push + 1).
    // Tick 2: pop first entry, arm cycles_remaining_ = 3 (bram 1 + phase 1 +
    //         the read cut).
    // Tick 3: drain 3 -> 2.   Tick 4: 2 -> 1.
    // Tick 5: drain 1 -> 0; SAME tick populates result_buffer_.
    f.tick();
    f.tick();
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

    // Tick again - the unit pops the second entry and arms its countdown. The
    // second entry has stood at the head since the first one popped, so its
    // admission cycle is long past.
    f.tick();
    REQUIRE(f.unit.busy());
    REQUIRE(f.unit.current_cycles_remaining() == 3);
    REQUIRE(f.stats.shared_mem_loads == 2);
}

TEST_CASE("SharedMemoryUnit: a divergent SHLD presents its own active mask",
          "[shared_memory][writeback]") {
    // The writeback boundary record carries the result's mask (§2.6, §4.7);
    // a result left at the all-lanes default would misreport a divergent load.
    constexpr uint32_t kMask = 0x0000F0F5u;
    ShUnitFixture f;
    f.push_armed(make_shared_entry(0, /*rd=*/5, /*is_load=*/true,
                                   stride1_words(), kMask));
    for (int k = 0; k < 8 && !f.unit.current_has_result(); ++k) f.tick();
    REQUIRE(f.unit.current_has_result());
    const WritebackEntry wb = f.unit.consume_result();
    REQUIRE(wb.dest_reg == 5);
    REQUIRE(wb.active_mask == kMask);
}

// ---------------------------------------------------------------------------
// Bug 1 regression: SharedMemoryUnit is structurally exempt from the
// writeback-stall freeze. Its commit() must not gate on
// wb_arbiter_->current_writeback_stalled(); otherwise an idle-pop cycle
// coincident with a freeze would lose the FIFO entry (the stage_pop applies
// via the ungated cross-stage FIFO commit pass while the unit's set_next()
// updates are discarded by the gated commit_all()).
//
// The stall is REGISTERED: the LDST-over-fixed/divide collision at cycle N
// freezes the domain at cycle N+1. Each case below therefore spends one cycle
// raising the collision and puts the event under test on the following,
// FROZEN cycle -- otherwise a gated commit() would pass the test unexercised.
//
// Spec oracles: gpu_architectural_spec.md §4.7 priority lattice (tier 1
// gather > tier 2 shared-mem) and the "Shared-memory unit is exempt from the
// writeback-stall freeze" bullet; §5.7 "Writeback path" loser-holds-against-
// gather wording; resources/timing_discipline.md rows 16 (stall consumers
// exclude shared mem) and 20 (loser-holds via next_release_, NOT
// writeback-stall self-gate).
// ---------------------------------------------------------------------------

namespace {

// Helper from test_writeback_arbiter_dual_ldst.cpp: build a queued LDST
// writeback entry to inject into a QueuedWritebackSource stub.
WritebackEntry make_queued_ldst_entry(uint32_t warp_id, uint8_t dest_reg) {
    WritebackEntry e;
    e.valid = true;
    e.warp_id = warp_id;
    e.dest_reg = dest_reg;
    e.source_unit = ExecUnit::LDST;
    return e;
}

}  // namespace

TEST_CASE("SharedMemoryUnit: idle-pop on writeback-stall cycle does NOT lose "
          "FIFO entry (Bug 1 regression)",
          "[shared_memory][writeback][regression]") {
    // Construction:
    //   gather_stub: QueuedWritebackSource<LDST>, presents a result.
    //   fixed_stub:  QueuedWritebackSource<ALU>,  presents a result.
    //     -> arbiter picks gather_stub as the LDST winner; fixed_stub is the
    //        preempted reserved-slot writeback -> writeback_stall_ asserts.
    //   unit (real SharedMemoryUnit): IDLE this cycle with a pending entry in
    //     its shared_mem_fifo_. evaluate() must pop the entry (idle path) and
    //     commit() must LATCH the popped state -- NOT gate on writeback_stall_.
    //
    // After the cycle:
    //   - The ungated cross-stage FIFO commit pass applies the stage_pop, so
    //     the FIFO shrinks to 0 regardless of whether the bug is present.
    //   - With the bug present (commit gated on writeback_stall_), the
    //     unit's busy_/cycles_remaining_/pending_entry_ set_next() values are
    //     discarded -> the unit stays idle -> the popped entry is LOST.
    //   - With the fix in place (commit ungated), the set_next() values are
    //     latched by commit_all() -> the unit is busy with the popped entry.

    Stats stats;
    Scoreboard scoreboard;
    WritebackArbiter arbiter(scoreboard, stats);

    QueuedWritebackSource gather_stub(ExecUnit::LDST);
    QueuedWritebackSource fixed_stub(ExecUnit::ALU);

    RegFifo<AddrGenFIFOEntry> shared_fifo;
    SharedMemoryUnit unit(kDefaultBanks, kDefaultBramLatency, stats);
    unit.set_shared_mem_fifo(&shared_fifo);

    // Registration order matches production convention (gather first; the
    // real SharedMemoryUnit second among LDST sources). The fixed stub is
    // not LDST so its position relative to the LDST sources doesn't matter
    // for arbitration.
    arbiter.add_source(&gather_stub);
    arbiter.add_source(&fixed_stub);
    arbiter.add_source(&unit);

    // The SHLD entry that will be popped on the frozen cycle. all_same_word
    // -> a fast load, so cycles_remaining_ arms to bram_latency (1) + one
    // phase + the read cut = 3. It is pushed so that it becomes head-visible
    // on the collision cycle (push + 1, where §5.7's admission rule holds the
    // pop) and poppable exactly on the frozen cycle (push + 2), so the pop
    // cannot happen anywhere else.
    const auto entry = make_shared_entry(/*warp_id=*/0, /*rd=*/5,
                                         /*is_load=*/true, all_same_word(7));
    shared_fifo.stage_push(entry);
    shared_fifo.commit();
    REQUIRE(shared_fifo.current_size() == 1);

    // Engineer the collision: gather presents an LDST result, ALU presents a
    // fixed-latency result. Arbiter picks gather (LDST winner); ALU is
    // preempted -> the stall equation fires and registers.
    gather_stub.enqueue(make_queued_ldst_entry(/*warp=*/0, /*dest=*/6));
    WritebackEntry alu_entry;
    alu_entry.valid = true;
    alu_entry.warp_id = 0;
    alu_entry.dest_reg = 7;
    alu_entry.source_unit = ExecUnit::ALU;
    fixed_stub.enqueue(alu_entry);

    scoreboard.seed_next();
    scoreboard.set_pending(0, 5);  // SHLD destination
    scoreboard.set_pending(0, 6);  // gather destination
    scoreboard.set_pending(0, 7);  // ALU destination
    scoreboard.commit();

    // ---- Collision cycle: raises the equation, freezes the NEXT cycle -----
    // The SHLD is head-visible for the first time here, so the admission
    // rule keeps the unit idle and the pop under test lands on the frozen
    // cycle below.
    unit.seed_next();
    scoreboard.seed_next();
    arbiter.evaluate();
    // Sanity: confirm the engineered scenario actually raised the equation
    // (this guards against a future change to the stall predicate
    // accidentally invalidating the test setup), and that the freeze it
    // produces has NOT landed yet.
    REQUIRE(stats.fixed_writeback_preempted_cycles == 1);
    REQUIRE_FALSE(arbiter.current_writeback_stalled());
    unit.evaluate();
    unit.commit();
    arbiter.commit();
    scoreboard.commit();
    shared_fifo.commit();
    REQUIRE_FALSE(unit.busy());
    REQUIRE(shared_fifo.current_size() == 1);

    // ---- Frozen cycle (mirrors the relevant slice of TimingModel::tick) ---
    //   1. arbiter.evaluate()    the registered stall reads back high here
    //   2. unit.seed_next() + unit.evaluate()  idle-pop path stages stage_pop
    //   3. unit.commit()         must NOT gate -- must latch the popped state
    //   4. arbiter.commit() / scoreboard.commit()
    //   5. shared_fifo.commit()  ungated cross-stage FIFO pass
    unit.seed_next();
    scoreboard.seed_next();

    arbiter.evaluate();
    REQUIRE(arbiter.current_writeback_stalled());

    unit.evaluate();
    unit.commit();
    arbiter.commit();
    scoreboard.commit();
    shared_fifo.commit();

    // The cross-stage FIFO pop applied unconditionally -- FIFO drained.
    REQUIRE(shared_fifo.current_size() == 0);

    // Bug 1 regression: the unit MUST have latched the popped entry. Under
    // the bug, commit() early-returns on the freeze, commit_all() does
    // not run, and these all stay at their default/idle values -- the popped
    // FIFO entry is then unrecoverable (it left the FIFO but never reached
    // the unit's internal state).
    REQUIRE(unit.busy());
    REQUIRE(unit.current_cycles_remaining() ==
            kDefaultBramLatency + 2);  // bram_latency + one phase + read cut
    REQUIRE(unit.active_warp().has_value());
    REQUIRE(*unit.active_warp() == 0);
    REQUIRE(unit.pending_entry() != nullptr);
    REQUIRE(unit.pending_entry()->dest_reg == 5);

    // Pop-time stats reflect the actual pop (these increment in evaluate();
    // they were never lost under the bug, but checking them keeps the test
    // a coherent end-to-end claim about a successful pop).
    REQUIRE(stats.shared_mem_loads == 1);
    REQUIRE(stats.shared_mem_conflict_histogram[0] == 1);
    REQUIRE(stats.shared_mem_bank_conflicts == 0);
}

TEST_CASE("SharedMemoryUnit: held-result on writeback-stall cycle keeps draining "
          "(Bug 1 regression, mid-drain variant)",
          "[shared_memory][writeback][regression]") {
    // Companion to the idle-pop case above. Asserts that a SharedMemoryUnit
    // currently DRAINING (cycles_remaining_ > 0) advances its countdown on a
    // FROZEN cycle. Before the fix, the gated commit_all() would freeze
    // cycles_remaining_ at its committed value -- so a SHLD whose drain
    // happened to overlap a long-running freeze cascade would take longer
    // than spec §5.7 promises.

    Stats stats;
    Scoreboard scoreboard;
    WritebackArbiter arbiter(scoreboard, stats);
    QueuedWritebackSource gather_stub(ExecUnit::LDST);
    QueuedWritebackSource fixed_stub(ExecUnit::ALU);

    RegFifo<AddrGenFIFOEntry> shared_fifo;
    SharedMemoryUnit unit(kDefaultBanks, kDefaultBramLatency, stats);
    unit.set_shared_mem_fifo(&shared_fifo);

    arbiter.add_source(&gather_stub);
    arbiter.add_source(&fixed_stub);
    arbiter.add_source(&unit);

    const auto entry = make_shared_entry(/*warp_id=*/0, /*rd=*/5,
                                         /*is_load=*/true,
                                         all_one_bank_distinct(kDefaultBanks));
    shared_fifo.stage_push(entry);
    shared_fifo.commit();

    // Tick twice with NO stall -- the head-visible cycle, then the pop -- to
    // arm cycles_remaining_ = bram_latency (1) + the word-serial load count
    // over 32 distinct words (2*32 + 3 = 67) = 68.
    for (int k = 0; k < 2; ++k) {
        unit.seed_next();
        unit.evaluate();
        unit.commit();
        shared_fifo.commit();
    }
    REQUIRE(unit.busy());
    REQUIRE(unit.current_cycles_remaining() ==
            kDefaultBramLatency + 2 * WARP_SIZE + 3);

    // Now drive the collision (gather + fixed both present) and, on the cycle
    // it freezes, check that the unit decrements cycles_remaining_ exactly
    // once and latches the new value, exactly as on a running cycle.
    gather_stub.enqueue(make_queued_ldst_entry(/*warp=*/0, /*dest=*/6));
    WritebackEntry alu_entry;
    alu_entry.valid = true;
    alu_entry.warp_id = 0;
    alu_entry.dest_reg = 7;
    alu_entry.source_unit = ExecUnit::ALU;
    fixed_stub.enqueue(alu_entry);

    scoreboard.seed_next();
    scoreboard.set_pending(0, 6);
    scoreboard.set_pending(0, 7);
    scoreboard.commit();

    // ---- Collision cycle: a RUNNING cycle that registers the freeze -------
    unit.seed_next();
    scoreboard.seed_next();
    arbiter.evaluate();
    REQUIRE(stats.fixed_writeback_preempted_cycles == 1);
    REQUIRE_FALSE(arbiter.current_writeback_stalled());
    unit.evaluate();
    unit.commit();
    arbiter.commit();
    scoreboard.commit();
    shared_fifo.commit();

    // ---- Frozen cycle: the countdown must still advance -------------------
    const uint32_t cycles_before = unit.current_cycles_remaining();
    unit.seed_next();
    scoreboard.seed_next();
    arbiter.evaluate();
    REQUIRE(arbiter.current_writeback_stalled());
    unit.evaluate();
    unit.commit();
    arbiter.commit();
    scoreboard.commit();
    shared_fifo.commit();

    // Bug 1 regression: cycles_remaining_ must have decremented by exactly 1
    // even though the domain was frozen this cycle. Under the bug,
    // commit_all() would have been gated and the value would still equal
    // cycles_before.
    REQUIRE(unit.current_cycles_remaining() == cycles_before - 1);
    REQUIRE(unit.busy());
    REQUIRE_FALSE(unit.current_has_result());  // still mid-drain
}

// ---------------------------------------------------------------------------
// Exemption double-consume guard: the SharedMemoryUnit WINS the writeback
// port while preempting a due fixed writeback (gather buffer ABSENT). This is
// the subtler half of the exemption -- the previous two cases have the gather
// buffer WINNING (shared mem idle-popping / mid-draining as a bystander); here
// the shared-mem unit itself is the LDST winner that asserts the stall.
//
// The contested cycle is arranged to be a FROZEN one: a first collision (a
// gather result over the same due fixed writeback) registers the freeze, and
// on the frozen cycle that follows the gather is gone and the shared-memory
// unit is the LDST winner over the fixed entry still held over from the
// collision -- the §4.7 stall-boundary shape, where the port keeps granting
// while the domain holds.
//
// The held SHLD result must retire EXACTLY ONCE and its buffer must free on
// that frozen cycle; the displaced fixed writeback defers and retires the next
// cycle. Under a gated commit() (no winner-exemption), the unit would skip its
// result-release on the frozen cycle, re-present the already-consumed result
// next cycle, and re-raise the equation every cycle -- an unending freeze /
// repeated GPRF write. The structural exemption (commit() ungated) is what
// lets the winner-side release land.
//
// Spec oracles: gpu_architectural_spec.md §4.7 priority lattice ("Shared-
// memory completion ... Preempts a ready fixed/divide writeback exactly as
// the gather buffer does") + the exemption bullet; §5.7 "Writeback path";
// timing_discipline.md row 20 (loser-holds via next_release_, applied by an
// ungated commit()).
// ---------------------------------------------------------------------------
TEST_CASE("SharedMemoryUnit: wins the port over a due fixed writeback (gather "
          "absent) -- retires once, fixed defers (exemption double-consume "
          "guard)",
          "[shared_memory][writeback][regression]") {
    Stats stats;
    Scoreboard scoreboard;
    WritebackArbiter arbiter(scoreboard, stats);

    QueuedWritebackSource gather_stub(ExecUnit::LDST);  // registered first, EMPTY
    QueuedWritebackSource fixed_stub(ExecUnit::ALU);    // the due fixed writeback

    RegFifo<AddrGenFIFOEntry> shared_fifo;
    SharedMemoryUnit unit(kDefaultBanks, kDefaultBramLatency, stats);
    unit.set_shared_mem_fifo(&shared_fifo);

    // Production registration order: gather first, shared-mem unit last among
    // the LDST sources. gather_stub stays EMPTY so the unit is the sole LDST
    // source with a result and therefore the LDST winner.
    arbiter.add_source(&gather_stub);
    arbiter.add_source(&fixed_stub);
    arbiter.add_source(&unit);

    // Drive a conflict-free SHLD (dest=5) to a HELD result without any arbiter
    // consume: a fast load -> cycles_remaining_ = bram(1) + 1 phase + the
    // read cut = 3, so five ticks (head visible, pop, 3->2, 2->1, 1->0 +
    // populate result_buffer_).
    shared_fifo.stage_push(make_shared_entry(/*warp=*/0, /*rd=*/5,
                                             /*is_load=*/true, stride1_words()));
    shared_fifo.commit();
    auto drive_unit = [&]() {
        unit.seed_next();
        unit.evaluate();
        unit.commit();
        shared_fifo.commit();
    };
    for (int k = 0; k < 5; ++k) drive_unit();
    REQUIRE(unit.current_has_result());

    // Enqueue the contending due fixed (ALU) writeback, plus a one-shot
    // gather result that owns the port for the collision cycle only.
    WritebackEntry alu_entry;
    alu_entry.valid = true;
    alu_entry.warp_id = 0;
    alu_entry.dest_reg = 7;
    alu_entry.source_unit = ExecUnit::ALU;
    fixed_stub.enqueue(alu_entry);
    gather_stub.enqueue(make_queued_ldst_entry(/*warp=*/0, /*dest=*/6));

    scoreboard.seed_next();
    scoreboard.set_pending(0, 5);  // SHLD destination
    scoreboard.set_pending(0, 6);  // gather destination
    scoreboard.set_pending(0, 7);  // ALU destination
    scoreboard.commit();

    // ---- Collision cycle: gather WINS, ALU is preempted, freeze registers --
    // The shared-mem unit loses to the gather buffer here (registration
    // order), so its next_release_ stays low and the held result re-presents.
    unit.seed_next();
    scoreboard.seed_next();
    arbiter.evaluate();
    REQUIRE(stats.fixed_writeback_preempted_cycles == 1);
    REQUIRE_FALSE(arbiter.current_writeback_stalled());
    unit.evaluate();
    unit.commit();
    arbiter.commit();
    scoreboard.commit();
    shared_fifo.commit();
    REQUIRE(unit.current_has_result());        // loser held its result
    REQUIRE(fixed_stub.current_has_result());  // preempted, still holding

    // ---- Contested FROZEN cycle: shared-mem unit WINS, ALU is preempted ----
    unit.seed_next();
    scoreboard.seed_next();
    arbiter.evaluate();        // sweep position #1; calls unit.consume_result()
    REQUIRE(arbiter.current_writeback_stalled());  // the freeze has landed
    REQUIRE(stats.fixed_writeback_preempted_cycles == 2);  // LDST over due fixed
    unit.evaluate();           // held result -> no-op
    unit.commit();             // exempt: applies next_release_, frees buffer
    arbiter.commit();
    scoreboard.commit();
    shared_fifo.commit();

    // Exactly-once retire: the held result is GONE and the unit is idle.
    REQUIRE_FALSE(unit.current_has_result());
    REQUIRE_FALSE(unit.busy());
    // The writeback that landed was the SHLD (dest 5), not the ALU.
    REQUIRE(arbiter.current_committed_entry().has_value());
    REQUIRE(arbiter.current_committed_entry()->dest_reg == 5);
    // The grant has only registered into the committed entry: its scoreboard
    // clear is staged from that rank at the arbiter's next evaluate (spec sec
    // 4.7, sec 8), so both bits still read pending here. The ALU's is pending
    // because its writeback is deferred, the SHLD's because the clear is one
    // cycle behind the grant.
    REQUIRE(scoreboard.current_pending(0, 5));
    REQUIRE(scoreboard.current_pending(0, 7));
    // The displaced ALU writeback was NOT consumed -- it still has its result.
    REQUIRE(fixed_stub.current_has_result());

    // ---- Next cycle: shared-mem drained, ALU retires uncontested ----------
    // Still a frozen cycle (the contested cycle raised the equation again),
    // and the held fixed writeback drains into the now-free port anyway: the
    // port is outside the freeze domain (§4.7).
    unit.seed_next();
    scoreboard.seed_next();
    arbiter.evaluate();
    REQUIRE(arbiter.current_writeback_stalled());
    REQUIRE(stats.fixed_writeback_preempted_cycles == 2);  // no LDST winner left
    unit.evaluate();
    unit.commit();
    arbiter.commit();
    scoreboard.commit();

    REQUIRE(arbiter.current_committed_entry().has_value());
    REQUIRE(arbiter.current_committed_entry()->dest_reg == 7);
    // The SHLD's clear lands on this cycle (two after its grant); the ALU's
    // grant is only registering now.
    REQUIRE_FALSE(scoreboard.current_pending(0, 5));
    REQUIRE(scoreboard.current_pending(0, 7));
    REQUIRE_FALSE(fixed_stub.current_has_result());  // consumed this cycle

    // ---- One more arbiter cycle: the ALU's clear lands, port idle ---------
    scoreboard.seed_next();
    arbiter.evaluate();
    arbiter.commit();
    scoreboard.commit();
    REQUIRE_FALSE(scoreboard.current_pending(0, 7));
    REQUIRE_FALSE(arbiter.current_committed_entry().has_value());
}

// ---------------------------------------------------------------------------
// Phased fixed bank->slot service (spec §5.7 "Phased fixed bank→slot service").
//
// A warp is served in `WARP_SIZE / shared_mem_banks` lane phases, low phase
// first; service cycle p carries lanes [p*banks, (p+1)*banks). Every clause of
// the fast-path detector that involves a ROW is therefore a PER-PHASE fold,
// while the butterfly controls (the per-bit XOR/force family test) are SHARED
// across the phases -- one detector verdict per access. The sections below
// pin each half of that split at the 16-bank architectural default, where the
// two are actually distinguishable (at 32 banks there is one phase and every
// per-phase clause degenerates to the whole-warp reading, which is why the
// 32-bank cases above cannot see the difference).
//
// Address vocabulary used below, all at 16 banks (bank = word & 15,
// row = word >> 4, phase = lane >> 4):
//   * "contiguous 128 B": word(l) = 16*R + l. Phase 0 is row R, phase 1 is
//     row R+1; t(l) = bank(l) ^ (l & 15) = 0 for every lane (all-XOR
//     bijective). Fast in BOTH directions.
//   * "column": word(l) = 32*l. Every lane lands in bank 0 and every lane
//     names a different row, so the rows differ WITHIN each phase. Routable
//     (bank is forced to the constant 0) but word-serial.
//   * "forced-bit pair map": word(l) = 16*(l&1) + (l&7). Bank bit 3 is forced
//     to 0, so lanes l and l+8 share a bank inside one phase -- they share a
//     word too, so no phase double-books a bank, but the rows still differ
//     within the phase. Whole-warp conflict degree 1, yet word-serial.
// ---------------------------------------------------------------------------

namespace {

// word(l) = 16*R + l at 16 banks: contiguous 128 bytes, one bank row per
// lane phase. Written generically so the same vector can be read at 8 / 16 /
// 32 banks (it is stride1_words(base_word), named for what §5.7 calls it).
std::array<uint32_t, WARP_SIZE> contiguous_words(uint32_t base_word) {
    return stride1_words(base_word);
}

// word(l) = stride * l: every lane in bank 0 when `stride` is a multiple of
// the bank count, with every lane naming a different row.
std::array<uint32_t, WARP_SIZE> column_words(uint32_t stride) {
    std::array<uint32_t, WARP_SIZE> a{};
    for (uint32_t l = 0; l < WARP_SIZE; ++l) a[l] = (stride * l) << 2;
    return a;
}

// word(l) = 16*(l&1) + (l&7): routable through a forced bank bit 3, rows
// alternating within each phase, and every intra-phase bank collision pair
// sharing its word (so the whole-warp conflict degree is 1).
std::array<uint32_t, WARP_SIZE> forced_bit_pair_words() {
    std::array<uint32_t, WARP_SIZE> a{};
    for (uint32_t l = 0; l < WARP_SIZE; ++l)
        a[l] = (16u * (l & 1u) + (l & 7u)) << 2;
    return a;
}

// word(l) = 16*(l&1) + (l&15): an identity bank map (t(l) == 0) whose rows
// alternate within each phase. Bijective, so fast as a store; not per-phase
// row-uniform, so word-serial as a load.
std::array<uint32_t, WARP_SIZE> alternating_row_identity_words() {
    std::array<uint32_t, WARP_SIZE> a{};
    for (uint32_t l = 0; l < WARP_SIZE; ++l)
        a[l] = (16u * (l & 1u) + (l & 15u)) << 2;
    return a;
}

// Drive a fixture through the pop and then all the way to the completion
// cycle, asserting the result NEVER surfaces early. Returns nothing; the
// caller has already checked the armed occupancy.
void require_drains_in(ShUnitFixture& f, uint32_t total_cycles) {
    // Tick 1 (already run by the caller) armed cycles_remaining = total_cycles.
    // `total_cycles` further ticks drain it to 0; the result buffer is
    // populated on the tick that reaches 0 and on no earlier tick.
    for (uint32_t i = 0; i < total_cycles - 1; ++i) {
        REQUIRE_FALSE(f.unit.current_has_result());
        f.tick();
    }
    REQUIRE_FALSE(f.unit.current_has_result());
    f.tick();
    REQUIRE(f.unit.current_cycles_remaining() == 0);
    REQUIRE(f.unit.current_has_result());
}

}  // namespace

// ---------------------------------------------------------------------------
// Claim: a butterfly-routable STORE occupies bram_latency + WARP_SIZE/banks
// cycles -- ONE bank cycle per lane phase -- and a butterfly-routable LOAD
// one more, the read network's pipeline cut (spec §5.7 "four service
// counts": fast store PHASES, fast load PHASES + 1).
//
// The same contiguous vector is fast at every geometry, so the charge is a
// pure readout of the phase count: stores 32 banks -> 1+1 = 2, 16 banks ->
// 1+2 = 3, 8 banks -> 1+4 = 5; loads one more at each. A fast path stubbed
// to a single service cycle fails the 16- and 8-bank sections; a model that
// charged loads and stores alike fails every load section.
// ---------------------------------------------------------------------------
TEST_CASE("SharedMemoryUnit: phased fast charge = bram_latency + WARP_SIZE/banks "
          "for a store, + 1 more for a load",
          "[shared_memory][timing]") {
    struct Case { uint32_t banks; uint32_t phases; };
    const std::array<Case, 3> cases = {Case{32, 1}, Case{16, 2}, Case{8, 4}};
    for (const auto& c : cases) {
        SECTION(std::string("banks=") + std::to_string(c.banks)) {
            const auto addrs = contiguous_words(0);
            // Precondition: the vector really is on the fast path at this
            // geometry, in both directions -- otherwise the occupancy below
            // would be measuring the word-serial drain instead.
            REQUIRE(smem_fixed_mapping_fast_path(addrs, c.banks, 0xFFFFFFFFu, true));
            REQUIRE(smem_fixed_mapping_fast_path(addrs, c.banks, 0xFFFFFFFFu, false));

            const uint32_t expected_store = kDefaultBramLatency + c.phases;
            const uint32_t expected_load = expected_store + 1;

            ShUnitFixture fl(c.banks, kDefaultBramLatency, /*fixed_mapping=*/true);
            fl.push_armed(make_shared_entry(0, /*rd=*/5, /*is_load=*/true, addrs));
            fl.tick();
            REQUIRE(fl.unit.busy());
            REQUIRE(fl.unit.current_cycles_remaining() == expected_load);
            require_drains_in(fl, expected_load);

            // A store on the same vector is charged the phase count alone
            // (the bijective arm), and frees busy_ without a writeback.
            ShUnitFixture fs(c.banks, kDefaultBramLatency, /*fixed_mapping=*/true);
            fs.push_armed(make_shared_entry(0, /*rd=*/0, /*is_load=*/false, addrs));
            fs.tick();
            REQUIRE(fs.unit.current_cycles_remaining() == expected_store);
            for (uint32_t i = 0; i < expected_store; ++i) {
                REQUIRE(fs.unit.busy());
                fs.tick();
            }
            REQUIRE_FALSE(fs.unit.busy());
            REQUIRE_FALSE(fs.unit.current_has_result());
        }
    }
}

// ---------------------------------------------------------------------------
// Claim: the two word-serial counts. A slow access serves one DISTINCT WORD
// per two-cycle election and then spends two delivery ranks before its last
// bank access, so a slow STORE costs 2W + 2 service cycles and a slow LOAD
// 2W + 3 -- the read network's cut again (spec §5.7 "four service counts").
//
// The forced-bit pair vector is routable but breaks the per-phase row rule
// in both directions, with W = 8 distinct words: store 1 + 18 = 19, load
// 1 + 19 = 20. A drain priced at W (one word per cycle) reads 9 / 9 and
// fails both; one that priced the election but not the ranks reads 17 / 18.
// ---------------------------------------------------------------------------
TEST_CASE("SharedMemoryUnit: word-serial charge = bram_latency + 2W + 2 for a "
          "store, 2W + 3 for a load",
          "[shared_memory][timing]") {
    const auto addrs = forced_bit_pair_words();
    REQUIRE_FALSE(smem_fixed_mapping_fast_path(addrs, 16, 0xFFFFFFFFu, false));
    REQUIRE_FALSE(smem_fixed_mapping_fast_path(addrs, 16, 0xFFFFFFFFu, true));
    REQUIRE(smem_distinct_word_count(addrs, 16) == 8);

    ShUnitFixture fs(16, kDefaultBramLatency, /*fixed_mapping=*/true);
    fs.push_armed(make_shared_entry(0, /*rd=*/0, /*is_load=*/false, addrs));
    fs.tick();
    REQUIRE(fs.unit.current_cycles_remaining() == kDefaultBramLatency + 2 * 8 + 2);
    for (uint32_t i = 0; i < kDefaultBramLatency + 2 * 8 + 2; ++i) {
        REQUIRE(fs.unit.busy());
        fs.tick();
    }
    REQUIRE_FALSE(fs.unit.busy());

    ShUnitFixture fl(16, kDefaultBramLatency, /*fixed_mapping=*/true);
    fl.push_armed(make_shared_entry(0, /*rd=*/5, /*is_load=*/true, addrs));
    fl.tick();
    REQUIRE(fl.unit.current_cycles_remaining() == kDefaultBramLatency + 2 * 8 + 3);
    require_drains_in(fl, kDefaultBramLatency + 2 * 8 + 3);
}

// ---------------------------------------------------------------------------
// Claim: FIFO admission at push + 2 (spec §5.7). An entry pushed at cycle p
// is head-visible at p + 1 and poppable at p + 2 at the earliest, whatever
// the unit was doing; an entry queued behind an in-flight access, which has
// stood at the head for longer than that by the time the unit frees, pops on
// the first idle cycle. A model that popped the head the cycle it appeared
// would take the first entry one tick early.
// ---------------------------------------------------------------------------
TEST_CASE("SharedMemoryUnit: a pushed entry pops at push + 2, never at push + 1",
          "[shared_memory][timing]") {
    ShUnitFixture f(16, kDefaultBramLatency, /*fixed_mapping=*/true);
    f.push(make_shared_entry(0, /*rd=*/0, /*is_load=*/false, contiguous_words(0)));

    // push + 1: head-visible, held.
    f.tick();
    REQUIRE_FALSE(f.unit.busy());
    REQUIRE(f.fifo.current_size() == 1);
    REQUIRE(f.stats.shared_mem_stores == 0);
    // push + 2: popped.
    f.tick();
    REQUIRE(f.unit.busy());
    REQUIRE(f.fifo.current_empty());
    REQUIRE(f.stats.shared_mem_stores == 1);

    // A second entry pushed while the first is in service (fast store: busy
    // for 1 + 2 = 3 cycles from the pop) pops on the first idle cycle -- its
    // own admission distance elapsed under the predecessor's occupancy.
    f.push(make_shared_entry(0, /*rd=*/0, /*is_load=*/false, contiguous_words(32)));
    f.tick();  // 3 -> 2
    f.tick();  // 2 -> 1
    REQUIRE(f.unit.busy());
    f.tick();  // 1 -> 0: the first store frees the unit
    REQUIRE_FALSE(f.unit.busy());
    REQUIRE(f.stats.shared_mem_stores == 1);
    f.tick();  // idle -> the second entry pops
    REQUIRE(f.unit.busy());
    REQUIRE(f.stats.shared_mem_stores == 2);
}

// ---------------------------------------------------------------------------
// Claim: store-path quiescence (spec §5.7). The predicate reads false while
// any entry is queued (a load head included -- the in-order FIFO can hide a
// store behind it), while a store is in service, and for ONE cycle after the
// store frees the unit (its last record is still landing on the bank write
// ports); a load in service on an empty queue leaves it true.
// ---------------------------------------------------------------------------
TEST_CASE("SharedMemoryUnit: store_path_quiescent tracks the queue, the store in "
          "service, and the landing cycle after it",
          "[shared_memory][timing]") {
    ShUnitFixture f(16, kDefaultBramLatency, /*fixed_mapping=*/true);
    REQUIRE(f.unit.current_store_path_quiescent());

    // A queued LOAD counts: the queue term is direction-blind.
    f.push(make_shared_entry(0, /*rd=*/5, /*is_load=*/true, contiguous_words(0)));
    REQUIRE_FALSE(f.unit.current_store_path_quiescent());
    f.tick();  // head-visible
    f.tick();  // pop: a load in service on an empty queue is quiescent
    REQUIRE(f.unit.busy());
    REQUIRE(f.unit.current_store_path_quiescent());
    while (!f.unit.current_has_result()) f.tick();
    (void)f.unit.consume_result();
    f.tick();
    REQUIRE_FALSE(f.unit.busy());

    // A store: non-quiescent from the push, through the service, and for one
    // cycle past busy_ clearing.
    f.push(make_shared_entry(0, /*rd=*/0, /*is_load=*/false, contiguous_words(0)));
    REQUIRE_FALSE(f.unit.current_store_path_quiescent());
    f.tick();  // head-visible
    REQUIRE_FALSE(f.unit.current_store_path_quiescent());
    f.tick();  // pop, cycles_remaining = 3
    REQUIRE(f.unit.busy());
    REQUIRE_FALSE(f.unit.current_store_path_quiescent());
    f.tick();  // 3 -> 2
    f.tick();  // 2 -> 1
    REQUIRE(f.unit.busy());
    REQUIRE_FALSE(f.unit.current_store_path_quiescent());
    f.tick();  // 1 -> 0: busy_ clears, the last record is still in flight
    REQUIRE_FALSE(f.unit.busy());
    REQUIRE_FALSE(f.unit.current_store_path_quiescent());
    f.tick();  // landed
    REQUIRE(f.unit.current_store_path_quiescent());
}

// ---------------------------------------------------------------------------
// Claim: the load fast-path row fold is PER PHASE, not per warp (spec §5.7:
// "A load is fast iff routable and EACH PHASE's lanes lie in one bank row...
// different phases may name different rows").
//
// The discriminator is one address vector read at two geometries. Words
// 16..47 straddle a bank-row boundary. At 16 banks that boundary falls
// exactly on the phase boundary (phase 0 = row 1, phase 1 = row 2), so each
// phase is row-uniform and the load is FAST. At 32 banks the same words are a
// single phase spanning two rows, so the load is SLOW. A whole-warp row fold
// -- the pre-phased reading -- would call the 16-bank case slow too.
// ---------------------------------------------------------------------------
TEST_CASE("smem_fixed_mapping_fast_path: a 16-bank load's row fold is per phase, "
          "not per warp",
          "[shared_memory]") {
    const auto addrs = contiguous_words(16);  // words 16..47
    // 16 banks: rows 1 and 2, one per phase -> fast as a load.
    REQUIRE(smem_fixed_mapping_fast_path(addrs, 16, 0xFFFFFFFFu, true));
    // 32 banks: one phase spanning rows 0 and 1 -> the read side cannot drive
    // two shared row addresses in one service cycle.
    REQUIRE_FALSE(smem_fixed_mapping_fast_path(addrs, 32, 0xFFFFFFFFu, true));
    // 8 banks: four phases, rows 2,3,4,5 -- still one row per phase.
    REQUIRE(smem_fixed_mapping_fast_path(addrs, 8, 0xFFFFFFFFu, true));

    // The butterfly controls, by contrast, are SHARED across phases: the same
    // vector is routable at every geometry (t(l) is constant warp-wide), which
    // is what lets one detector verdict cover both service cycles.
    for (uint32_t banks : {8u, 16u, 32u}) {
        REQUIRE(smem_fixed_mapping_fast_path(addrs, banks, 0xFFFFFFFFu, false));
    }
}

// ---------------------------------------------------------------------------
// Claim: a routable load whose rows differ WITHIN a phase drains word-serially
// at one distinct word per cycle (spec §5.7 word-serial bullet: "an access
// outside the family, OR a fast-load shape with a non-uniform phase row").
//
// word(l) = 32*l at 16 banks: bank(l) = 0 for every lane, so the mapping IS
// routable (every bank bit is forced to a constant) -- routability alone must
// not buy the fast path. Each phase holds 16 lanes on bank 0 naming 16
// different rows.
// ---------------------------------------------------------------------------
TEST_CASE("smem_fixed_mapping_fast_path: 16-bank rows differing within a phase "
          "are word-serial despite being routable",
          "[shared_memory]") {
    const auto addrs = column_words(32);
    REQUIRE_FALSE(smem_fixed_mapping_fast_path(addrs, 16, 0xFFFFFFFFu, true));
    REQUIRE_FALSE(smem_fixed_mapping_fast_path(addrs, 16, 0xFFFFFFFFu, false));
    REQUIRE(smem_distinct_word_count(addrs, 16) == WARP_SIZE);

    // Occupancy is the word-serial load count over 32 distinct words, not the
    // phase count: 1 + (2*32 + 3) = 68.
    ShUnitFixture f(16, kDefaultBramLatency, /*fixed_mapping=*/true);
    f.push_armed(make_shared_entry(0, /*rd=*/5, /*is_load=*/true, addrs));
    f.tick();
    REQUIRE(f.unit.current_cycles_remaining() ==
            kDefaultBramLatency + 2 * WARP_SIZE + 3);
    require_drains_in(f, kDefaultBramLatency + 2 * WARP_SIZE + 3);
}

// ---------------------------------------------------------------------------
// Claim (store, bijective arm): at 16 banks a stride-1 32-lane store is FAST
// -- "two lanes then share a bank iff their indices are congruent mod banks,
// i.e. iff they sit in different phases, so no phase double-books a bank"
// (spec §5.7). Cross-phase bank sharing is not a conflict.
//
// This is the sharpest separation between the phased service model and the
// legacy bank-parallel one: the whole-warp conflict degree of this access is
// 2 (each of the 16 banks holds two distinct words), so a fast-path detector
// gated on "degree == 1" -- or on any whole-warp bank-occupancy count --
// rejects it. The phased detector accepts it and charges 2 service cycles.
// ---------------------------------------------------------------------------
TEST_CASE("smem_fixed_mapping_fast_path: 16-bank stride-1 store is bijective "
          "across phases, not conflicted",
          "[shared_memory][timing]") {
    const auto addrs = contiguous_words(0);
    // Whole-warp view: banks are double-booked.
    REQUIRE(bank_conflict_degree(addrs, 16) == 2);
    // Phased view: every phase is conflict-free by construction.
    REQUIRE(smem_fixed_mapping_fast_path(addrs, 16, 0xFFFFFFFFu, false));
    REQUIRE(smem_access_pattern(addrs, 16) == Stats::SmemAccessPattern::IDENTITY);

    ShUnitFixture f(16, kDefaultBramLatency, /*fixed_mapping=*/true);
    f.push_armed(make_shared_entry(0, /*rd=*/0, /*is_load=*/false, addrs));
    f.tick();
    // 1 + 2 phases. A degree-driven charge would read 1 + 2 as well, so the
    // discriminating assertion is the predicate above plus the word-serial
    // contrast case below (which a degree-driven charge would price at 2).
    REQUIRE(f.unit.current_cycles_remaining() == kDefaultBramLatency + 2);
}

// ---------------------------------------------------------------------------
// Claim (store, row arm): a force-mapping store whose rows differ within a
// phase is word-serial. Spec §5.7 gives a store exactly two fast arms --
// all-XOR bijective, or per-phase row-uniform -- and this vector is neither,
// even though it is routable AND has whole-warp conflict degree 1.
//
// This is the 16-bank analogue of the 32-bank "force-bit multi-row store is
// slow" case above, and it is the one that separates the fixed-mapping charge
// from the legacy charge numerically: legacy prices it at 1 + degree(1) = 2,
// the phased datapath at 1 + (2 * distinct_words(8) + 2) = 19.
// ---------------------------------------------------------------------------
TEST_CASE("smem_fixed_mapping_fast_path: 16-bank forced-bit store with an "
          "intra-phase row break is word-serial",
          "[shared_memory][timing]") {
    const auto addrs = forced_bit_pair_words();
    REQUIRE(bank_conflict_degree(addrs, 16) == 1);
    REQUIRE(smem_distinct_word_count(addrs, 16) == 8);
    REQUIRE_FALSE(smem_fixed_mapping_fast_path(addrs, 16, 0xFFFFFFFFu, false));
    REQUIRE_FALSE(smem_fixed_mapping_fast_path(addrs, 16, 0xFFFFFFFFu, true));
    REQUIRE(smem_access_pattern(addrs, 16) == Stats::SmemAccessPattern::MULTI_ROW);

    ShUnitFixture f(16, kDefaultBramLatency, /*fixed_mapping=*/true);
    f.push_armed(make_shared_entry(0, /*rd=*/0, /*is_load=*/false, addrs));
    f.tick();
    REQUIRE(f.unit.current_cycles_remaining() == kDefaultBramLatency + 2 * 8 + 2);
}

// ---------------------------------------------------------------------------
// Claim: the load/store asymmetry survives the phase split. An identity bank
// map whose rows alternate within a phase is bijective (t(l) == 0 warp-wide),
// so the write network carries the per-lane rows and the STORE is fast; the
// read side drives one shared row per service cycle, so the LOAD is
// word-serial (spec §5.7, both fast-path arms).
// ---------------------------------------------------------------------------
TEST_CASE("smem_fixed_mapping_fast_path: 16-bank alternating-row identity is "
          "fast as a store, word-serial as a load",
          "[shared_memory][timing]") {
    const auto addrs = alternating_row_identity_words();
    REQUIRE(smem_fixed_mapping_fast_path(addrs, 16, 0xFFFFFFFFu, false));
    REQUIRE_FALSE(smem_fixed_mapping_fast_path(addrs, 16, 0xFFFFFFFFu, true));
    REQUIRE(smem_distinct_word_count(addrs, 16) == 16);

    ShUnitFixture fs(16, kDefaultBramLatency, /*fixed_mapping=*/true);
    fs.push_armed(make_shared_entry(0, /*rd=*/0, /*is_load=*/false, addrs));
    fs.tick();
    REQUIRE(fs.unit.current_cycles_remaining() == kDefaultBramLatency + 2);

    // The load is word-serial over its 16 distinct words: 2*16 + 3 = 35.
    ShUnitFixture fl(16, kDefaultBramLatency, /*fixed_mapping=*/true);
    fl.push_armed(make_shared_entry(0, /*rd=*/5, /*is_load=*/true, addrs));
    fl.tick();
    REQUIRE(fl.unit.current_cycles_remaining() == kDefaultBramLatency + 2 * 16 + 3);
    require_drains_in(fl, kDefaultBramLatency + 2 * 16 + 3);
}

// ---------------------------------------------------------------------------
// Claim: CONFLICTED is an INTRA-PHASE property. Two lanes on one bank with
// different words cost extra cycles only when the phased service would have
// to serve them on the same cycle (spec §5.7: the phased service "makes an
// intra-phase collision the only kind that costs extra cycles").
//
// The two halves use the SAME word pair {0, 16} on the SAME bank (0) and
// differ only in which lanes hold them:
//   * lanes 0 and 1 -> both in phase 0 -> CONFLICTED, off the fast path.
//   * lanes 0 and 16 -> one per phase -> IDENTITY, on the fast path.
// A classifier or detector that folded banks warp-wide would call both
// CONFLICTED; one that ignored banks entirely would call both IDENTITY.
// ---------------------------------------------------------------------------
TEST_CASE("smem_access_pattern: a bank collision counts only within a phase",
          "[shared_memory]") {
    using P = Stats::SmemAccessPattern;
    std::array<uint32_t, WARP_SIZE> same_phase{};
    same_phase[0] = 0u << 2;
    same_phase[1] = 16u << 2;
    REQUIRE(smem_access_pattern(same_phase, 16, 0x00000003u) == P::CONFLICTED);
    REQUIRE_FALSE(
        smem_fixed_mapping_fast_path(same_phase, 16, 0x00000003u, true));

    std::array<uint32_t, WARP_SIZE> split_phase{};
    split_phase[0] = 0u << 2;
    split_phase[16] = 16u << 2;
    REQUIRE(smem_access_pattern(split_phase, 16, 0x00010001u) == P::IDENTITY);
    REQUIRE(smem_fixed_mapping_fast_path(split_phase, 16, 0x00010001u, true));

    // Full-warp form of the same split: one perturbed lane inside phase 0
    // turns a fast contiguous load into a word-serial CONFLICTED access.
    auto perturbed = contiguous_words(64);   // words 64..95, rows 4 and 5
    perturbed[1] = 144u << 2;                // bank 0, row 9 -- collides with lane 0
    REQUIRE(smem_access_pattern(perturbed, 16) == P::CONFLICTED);
    REQUIRE_FALSE(smem_fixed_mapping_fast_path(perturbed, 16, 0xFFFFFFFFu, true));
    REQUIRE(smem_distinct_word_count(perturbed, 16) == WARP_SIZE);

    ShUnitFixture f(16, kDefaultBramLatency, /*fixed_mapping=*/true);
    f.push_armed(make_shared_entry(0, /*rd=*/5, /*is_load=*/true, perturbed));
    f.tick();
    // 32 distinct words, word-serial as a load: 1 + (2*32 + 3).
    REQUIRE(f.unit.current_cycles_remaining() ==
            kDefaultBramLatency + 2 * WARP_SIZE + 3);
}

// ---------------------------------------------------------------------------
// Claim: every smem_access_pattern class is reachable at 16 banks with the
// per-phase buckets in force, and the class precedence (CONFLICTED >
// BROADCAST > MULTI_ROW > SEG_BROADCAST > IDENTITY/XOR_PERM > ROW_PERM) is
// the phased one (spec §5.7 + the shared_mem_pattern_* counter table in
// trace_and_perf_counters.md).
//
// The load-bearing case is IDENTITY: at 16 banks the whole-warp bank degree
// of a stride-1 access is 2, so a classifier that had not been re-based on
// phases would bucket the dominant workload idiom as CONFLICTED.
// ---------------------------------------------------------------------------
TEST_CASE("smem_access_pattern: per-phase buckets at 16 banks",
          "[shared_memory]") {
    using P = Stats::SmemAccessPattern;
    constexpr uint32_t kBanks = 16;
    constexpr uint32_t kRow = 4;
    std::array<uint32_t, WARP_SIZE> identity{}, xorperm{}, bcast{}, seg{},
        rowperm{};
    for (uint32_t l = 0; l < WARP_SIZE; ++l) {
        const uint32_t phase = l >> 4;
        const uint32_t sub = l & 15u;
        identity[l] = ((kRow + phase) * 16u + sub) << 2;
        xorperm[l] = ((kRow + phase) * 16u + (sub ^ 5u)) << 2;
        bcast[l] = 77u << 2;
        seg[l] = ((kRow + phase) * 16u + (sub & ~3u)) << 2;
        rowperm[l] = ((kRow + phase) * 16u + ((sub + 1u) & 15u)) << 2;
    }

    // Stride-1: whole-warp degree 2, but every phase is conflict-free.
    REQUIRE(bank_conflict_degree(identity, kBanks) == 2);
    REQUIRE(smem_access_pattern(identity, kBanks) == P::IDENTITY);
    // Constant nonzero butterfly key.
    REQUIRE(smem_access_pattern(xorperm, kBanks) == P::XOR_PERM);
    // One distinct word warp-wide outranks every shape test.
    REQUIRE(smem_access_pattern(bcast, kBanks) == P::BROADCAST);
    // Per-phase row-uniform with same-phase duplicate words.
    REQUIRE(smem_access_pattern(seg, kBanks) == P::SEG_BROADCAST);
    // Same-row-per-phase bijection outside the XOR/force family.
    REQUIRE(smem_access_pattern(rowperm, kBanks) == P::ROW_PERM);
    // A phase spanning two rows with no intra-phase bank collision.
    REQUIRE(smem_access_pattern(alternating_row_identity_words(), kBanks) ==
            P::MULTI_ROW);

    // Cost split that goes with the classes: the four in-family shapes are
    // fast (2 service cycles) and ROW_PERM is not routable at all.
    for (const auto* v : {&identity, &xorperm, &bcast, &seg}) {
        REQUIRE(smem_fixed_mapping_fast_path(*v, kBanks, 0xFFFFFFFFu, true));
        REQUIRE(smem_fixed_mapping_fast_path(*v, kBanks, 0xFFFFFFFFu, false));
    }
    REQUIRE_FALSE(smem_fixed_mapping_fast_path(rowperm, kBanks, 0xFFFFFFFFu, true));
    REQUIRE_FALSE(smem_fixed_mapping_fast_path(rowperm, kBanks, 0xFFFFFFFFu, false));
}

// ---------------------------------------------------------------------------
// Claim: shared_mem_fixed_mapping = false restores the legacy bank-parallel
// conflict-degree charge at 16 banks too (spec §5.7 "Legacy conflict-degree
// charge... retained for A/B comparison"), and the two charges genuinely
// disagree there.
//
// The forced-bit pair vector is the separator: degree 1 (legacy prices it at
// bram_latency + 1) versus 8 distinct words (the datapath prices a store at
// bram_latency + 2*8 + 2). A single shared charge path would return the same
// number for both fixtures.
// ---------------------------------------------------------------------------
TEST_CASE("SharedMemoryUnit: the legacy degree charge and the phased charge "
          "disagree at 16 banks",
          "[shared_memory][timing]") {
    const auto addrs = forced_bit_pair_words();

    ShUnitFixture legacy(16, kDefaultBramLatency, /*fixed_mapping=*/false);
    legacy.push_armed(make_shared_entry(0, /*rd=*/0, /*is_load=*/false, addrs));
    legacy.tick();
    REQUIRE(legacy.unit.current_cycles_remaining() == kDefaultBramLatency + 1);

    ShUnitFixture phased(16, kDefaultBramLatency, /*fixed_mapping=*/true);
    phased.push_armed(make_shared_entry(0, /*rd=*/0, /*is_load=*/false, addrs));
    phased.tick();
    REQUIRE(phased.unit.current_cycles_remaining() == kDefaultBramLatency + 2 * 8 + 2);

    // Both fixtures record the same prospective split regardless of which
    // charge is in force (spec §5.7: the three helpers are the single source
    // of truth for the charge AND the counters).
    REQUIRE(legacy.stats.shared_mem_fixed_slow_accesses == 1);
    REQUIRE(legacy.stats.shared_mem_fixed_slow_cycles == 8);
    REQUIRE(phased.stats.shared_mem_fixed_slow_accesses == 1);
    REQUIRE(phased.stats.shared_mem_fixed_slow_cycles == 8);

    // ...and the contiguous vector is counted on the FAST side at 16 banks in
    // both modes, where the legacy charge (degree 2) and the phased charge
    // (2 service cycles) happen to coincide.
    ShUnitFixture fast(16, kDefaultBramLatency, /*fixed_mapping=*/true);
    fast.push_armed(make_shared_entry(0, /*rd=*/5, /*is_load=*/true, contiguous_words(0)));
    fast.tick();
    REQUIRE(fast.stats.shared_mem_fixed_fast_accesses == 1);
    REQUIRE(fast.stats.shared_mem_fixed_slow_accesses == 0);
}

// ---------------------------------------------------------------------------
// Claim (spec §4.3 / §4.7 / §5.7): a RESERVED SHLD is not held to its slot.
// The unit presents a completed load at its natural completion whatever the
// deadline stamped on it says, and the arbiter ranks it as an LDST-typed
// source: presented beside a due fixed writeback it takes the port, the fixed
// entry is preempted, the writeback-stall equation fires, and the preemption
// is attributed to the scratchpad path (smem_writeback_preempt_cycles). A
// model that withheld the result until its deadline would leave the fixed
// entry uncontested here and both counters at zero.
// ---------------------------------------------------------------------------
TEST_CASE("SharedMemoryUnit: a reserved SHLD completing before its slot presents "
          "at once and preempts a due fixed writeback",
          "[shared_memory][writeback][timing]") {
    Stats stats;
    Scoreboard scoreboard;
    WritebackArbiter arbiter(scoreboard, stats);

    QueuedWritebackSource gather_stub(ExecUnit::LDST);  // registered first, EMPTY
    QueuedWritebackSource fixed_stub(ExecUnit::ALU);    // the due fixed writeback

    RegFifo<AddrGenFIFOEntry> shared_fifo;
    SharedMemoryUnit unit(16, kDefaultBramLatency, stats);
    unit.set_shared_mem_fifo(&shared_fifo);
    arbiter.add_source(&gather_stub);
    arbiter.add_source(&fixed_stub);
    arbiter.add_source(&unit);

    // A reserved load whose slot is far in the future (the deadline is in
    // the scheduler's logical clock; no scheduler is wired, so nothing can
    // even read it -- the point is that nothing needs to).
    auto entry = make_shared_entry(/*warp=*/0, /*rd=*/5, /*is_load=*/true,
                                   contiguous_words(0));
    entry.smem_wb_deadline = 1000;
    shared_fifo.stage_push(entry);
    shared_fifo.commit();

    auto drive_unit = [&]() {
        unit.seed_next();
        unit.evaluate();
        unit.commit();
        shared_fifo.commit();
    };
    // Head visible, pop (1 + 2 phases + read cut = 4), 4->3, 3->2, 2->1.
    for (int k = 0; k < 5; ++k) drive_unit();
    REQUIRE(unit.busy());
    REQUIRE_FALSE(unit.current_has_result());
    drive_unit();  // 1->0: the result is presented at natural completion
    REQUIRE(unit.current_has_result());

    // A due fixed writeback contends on the same cycle.
    WritebackEntry alu_entry;
    alu_entry.valid = true;
    alu_entry.warp_id = 0;
    alu_entry.dest_reg = 7;
    alu_entry.source_unit = ExecUnit::ALU;
    fixed_stub.enqueue(alu_entry);
    scoreboard.seed_next();
    scoreboard.set_pending(0, 5);
    scoreboard.set_pending(0, 7);
    scoreboard.commit();

    unit.seed_next();
    scoreboard.seed_next();
    arbiter.evaluate();
    // The SHLD won the port over the due fixed entry: the equation fired and
    // is attributed to the scratchpad.
    REQUIRE(stats.fixed_writeback_preempted_cycles == 1);
    REQUIRE(stats.smem_writeback_preempt_cycles == 1);
    REQUIRE_FALSE(arbiter.current_writeback_stalled());  // registered: lands next cycle
    unit.evaluate();
    unit.commit();
    arbiter.commit();
    scoreboard.commit();
    shared_fifo.commit();
    REQUIRE(arbiter.current_committed_entry().has_value());
    REQUIRE(arbiter.current_committed_entry()->dest_reg == 5);
    REQUIRE(arbiter.current_committed_entry()->from_scratchpad);
    REQUIRE_FALSE(unit.current_has_result());  // consumed exactly once
    REQUIRE(fixed_stub.current_has_result());  // the loser holds

    // The freeze lands on the following cycle and the held fixed entry drains
    // into the now-free port (the port is outside the freeze domain).
    unit.seed_next();
    scoreboard.seed_next();
    arbiter.evaluate();
    REQUIRE(arbiter.current_writeback_stalled());
    REQUIRE(stats.writeback_frozen_cycles == 1);
    REQUIRE(stats.fixed_writeback_preempted_cycles == 1);  // no second event
    unit.evaluate();
    unit.commit();
    arbiter.commit();
    scoreboard.commit();
    REQUIRE(arbiter.current_committed_entry()->dest_reg == 7);
    REQUIRE_FALSE(arbiter.current_committed_entry()->from_scratchpad);
}
