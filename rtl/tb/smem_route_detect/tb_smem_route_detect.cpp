// tb_smem_route_detect — smoke coverage for rtl/core/smem_route_detect.sv, the
// scratchpad's fixed-mapping routability detector (spec §5.7).
//
// TWO REFERENCES, and they are independent of each other:
//
//   * The timing model's own smem_fixed_mapping_fast_path() is linked in and
//     asked the same question about the same addresses. The two
//     implementations MUST agree bit for bit — the sim charges the occupancy
//     the RTL then takes, so a divergence is a cycle-count divergence.
//   * The named idiom vectors below state what the answer OUGHT to be from the
//     access pattern alone (identity, XOR-swizzle, broadcast, segmented
//     broadcast, rotation, row straddle, force-bit multi-row), so a shared
//     mistake in the two implementations is still visible where the idiom's
//     verdict is obvious.
//
// WHAT THE CONTROLS ARE CHECKED AGAINST. A verdict is only useful if the mode
// and value bits it emits actually route the mapping, so every fast vector is
// replayed through the network rule — for the delivered position of each
// active lane — rather than compared against a second copy of the detector's
// own folds. A detector that answered "fast" with wrong controls would pass a
// verdict-only test and corrupt every access.
#include "catch.hpp"

#include "Vsmem_route_detect.h"
#include "verilated.h"

#include "gpu_sim/timing/shared_memory_unit.h"

#include "smem_tb_common.h"

#include <array>
#include <cstdint>
#include <string>

namespace {

using smem_tb::set_field;

constexpr int kLanes = 32;
constexpr int kBanks = 32;
constexpr int kWidxW = 30;
constexpr uint32_t kSizeWords = 8192;      // shared_mem_size_words

struct Verdict {
    bool fast_load = false;
    bool fast_store = false;
    uint32_t mode = 0;
    uint32_t value = 0;
    uint32_t shared_row = 0;
    bool shared_oob = false;
};

// One access: 32 lane WORD indices plus the active mask.
struct Access {
    std::array<uint32_t, kLanes> word{};
    uint32_t active_mask = 0xFFFFFFFFu;

    std::array<uint32_t, kLanes> byte_addr() const {
        std::array<uint32_t, kLanes> out{};
        for (int i = 0; i < kLanes; i++) {
            out[static_cast<size_t>(i)] = word[static_cast<size_t>(i)] << 2;
        }
        return out;
    }
};

Verdict detect(const Access& access) {
    Vsmem_route_detect dut;
    for (int i = 0; i < kLanes; i++) {
        set_field(&dut.lane_word[0], i * kWidxW, kWidxW,
                  access.word[static_cast<size_t>(i)] & 0x3FFFFFFFu);
    }
    dut.active = access.active_mask;
    dut.eval();
    Verdict v;
    // smem_route_verdict_t is a packed struct, so its FIRST member occupies
    // the most significant bits: fast_load[20], fast_store[19], mode[18:14],
    // value[13:9], shared_row[8:1], shared_oob[0].
    const uint32_t raw = dut.verdict;
    v.shared_oob = (raw & 1u) != 0u;
    v.shared_row = (raw >> 1) & 0xFFu;
    v.value = (raw >> 9) & 0x1Fu;
    v.mode = (raw >> 14) & 0x1Fu;
    v.fast_store = ((raw >> 19) & 1u) != 0u;
    v.fast_load = ((raw >> 20) & 1u) != 0u;
    return v;
}

// Every check a fast verdict owes, run against the access itself.
void check_fast_controls(const Access& access, const Verdict& v,
                         bool is_load) {
    for (int i = 0; i < kLanes; i++) {
        if (((access.active_mask >> i) & 1u) == 0u) continue;
        const uint32_t word = access.word[static_cast<size_t>(i)];
        const uint32_t bank = word & (kBanks - 1u);
        INFO("lane " << i);
        REQUIRE(smem_tb::smem_routed_bank(static_cast<uint32_t>(i), v.mode,
                                          v.value) == bank);
        if (is_load) {
            // The load path reads ONE row on every bank, so the shared row and
            // the range verdict must be this lane's too.
            REQUIRE(v.shared_row == ((word >> 5) & 0xFFu));
            REQUIRE(v.shared_oob == (word >= kSizeWords));
        }
    }
}

void check_against_sim(const Access& access, const Verdict& v) {
    const auto addr = access.byte_addr();
    const bool sim_load = gpu_sim::smem_fixed_mapping_fast_path(
        addr, kBanks, access.active_mask, true);
    const bool sim_store = gpu_sim::smem_fixed_mapping_fast_path(
        addr, kBanks, access.active_mask, false);
    REQUIRE(v.fast_load == sim_load);
    REQUIRE(v.fast_store == sim_store);
}

// Builds an access from a lane -> word function.
template <typename Fn>
Access make(Fn word_of, uint32_t active_mask = 0xFFFFFFFFu) {
    Access a;
    a.active_mask = active_mask;
    for (int i = 0; i < kLanes; i++) {
        a.word[static_cast<size_t>(i)] = word_of(static_cast<uint32_t>(i));
    }
    return a;
}

// One vector, checked from both directions.
void expect(const std::string& name, const Access& access, bool want_load,
            bool want_store) {
    const Verdict v = detect(access);
    INFO(name);
    check_against_sim(access, v);
    REQUIRE(v.fast_load == want_load);
    REQUIRE(v.fast_store == want_store);
    if (want_load) check_fast_controls(access, v, true);
    if (want_store) check_fast_controls(access, v, false);
}

}  // namespace

// ===========================================================================
// The idioms the workloads produce
// ===========================================================================
TEST_CASE("SmemRouteDetect: identity, XOR-swizzle and broadcast are fast",
          "[rtl][smem][detect]") {
    // Stride-1 within one row: lane l -> bank l, one row. The commonest access
    // in the corpus and the one the whole fast path exists for.
    expect("identity", make([](uint32_t l) { return 64u * 32u + l; }), true,
           true);

    // The XOR swizzle the tile kernels use: lane l -> bank l ^ 3, still one
    // row. A single all-XOR value vector carries it.
    expect("xor swizzle", make([](uint32_t l) { return 64u * 32u + (l ^ 3u); }),
           true, true);

    // Full broadcast: every lane reads one word. Every bit forces, and the
    // read network's duplicate mode delivers it in one cycle.
    expect("broadcast", make([](uint32_t) { return 64u * 32u + 7u; }), true,
           true);

    // Segmented broadcast: the low two lane bits are ignored, so bits 0 and 1
    // force and the rest XOR — the mixed-mode case.
    expect("segmented broadcast",
           make([](uint32_t l) { return 64u * 32u + ((l >> 2) << 2); }), true,
           true);
}

TEST_CASE("SmemRouteDetect: a rotation is not in the family",
          "[rtl][smem][detect]") {
    // lane l -> bank (l + 1) % 32. Adding is not XORing: t(l) = bank ^ l
    // disagrees on the carry bits, and so does bank, so the mapping is
    // unroutable in both directions.
    expect("rotate by one",
           make([](uint32_t l) { return 64u * 32u + ((l + 1u) & 31u); }), false,
           false);
}

TEST_CASE("SmemRouteDetect: a straddling row is load-slow and store-fast",
          "[rtl][smem][detect]") {
    // word = 16 + l. The mapping lane l -> bank (16 + l) & 31 is exactly the
    // XOR by 16 (adding 16 to a 5-bit value never carries past bit 4), so it
    // is all-XOR bijective; what splits the access is that words 16..47 span
    // TWO bank rows. A load needs one shared row and is therefore slow, while
    // the store's bijective arm carries a row per lane and is fast.
    const Access a = make([](uint32_t l) { return 16u + l; });
    const Verdict v = detect(a);
    check_against_sim(a, v);
    REQUIRE(!v.fast_load);
    REQUIRE(v.fast_store);
    REQUIRE(v.mode == 0u);          // all-XOR: no bit forces
    check_fast_controls(a, v, false);
}

TEST_CASE("SmemRouteDetect: a force-bit multi-row store is slow",
          "[rtl][smem][detect]") {
    // word = (l & 1) * 32 + (l & 15): bank = word & 31 collapses lanes onto
    // 16 banks (bit 4 of the bank is always 0, a forced bit) while the ROW
    // alternates with lane bit 0. Its conflict degree is 1, but the store fast
    // path is deliberately narrowed to bijective-or-row-uniform, so this takes
    // the word-serial path — the narrowing that keeps a collision-group row
    // compare out of the detector.
    const Access a =
        make([](uint32_t l) { return ((l & 1u) * 32u) + (l & 15u); });
    const Verdict v = detect(a);
    check_against_sim(a, v);
    REQUIRE(!v.fast_load);
    REQUIRE(!v.fast_store);
}

TEST_CASE("SmemRouteDetect: an inactive lane is excluded from every fold",
          "[rtl][smem][detect]") {
    // A rotation in the odd lanes, an identity in the even ones. With every
    // lane active the access is unroutable; with the odd lanes masked out the
    // remaining mapping is a plain identity and must read fast, controls and
    // all. A detector that folded stale lanes would report the unroutable
    // answer for both.
    const auto word_of = [](uint32_t l) {
        return (l & 1u) != 0u ? (64u * 32u + ((l + 5u) & 31u))
                              : (64u * 32u + l);
    };
    expect("mixed, all lanes active", make(word_of), false, false);
    expect("mixed, odd lanes masked out", make(word_of, 0x55555555u), true,
           true);

    // The same exclusion on the row fold: an inactive lane in another row must
    // not break row uniformity.
    const auto straddle = [](uint32_t l) {
        return (l == 7u) ? (200u * 32u + 7u) : (64u * 32u + l);
    };
    expect("stale lane in another row, active", make(straddle), false, true);
    expect("stale lane in another row, masked out",
           make(straddle, 0xFFFFFF7Fu), true, true);
}

TEST_CASE("SmemRouteDetect: the range verdict rides the shared row",
          "[rtl][smem][detect]") {
    // An entirely out-of-range broadcast: still routable and row-uniform, so
    // the verdict is fast, and shared_oob is what tells the consumer to enable
    // no bank and return zeros (spec §5.7's no-fault path).
    const Access a = make([](uint32_t) { return kSizeWords + 5u; });
    const Verdict v = detect(a);
    check_against_sim(a, v);
    REQUIRE(v.fast_load);
    REQUIRE(v.shared_oob);

    // In range, and the same shape: the verdict must not fire on an address
    // that merely has high row bits.
    const Access b = make([](uint32_t) { return kSizeWords - 32u + 5u; });
    const Verdict vb = detect(b);
    check_against_sim(b, vb);
    REQUIRE(vb.fast_load);
    REQUIRE(!vb.shared_oob);
    REQUIRE(vb.shared_row == (((kSizeWords - 32u + 5u) >> 5) & 0xFFu));
}

TEST_CASE("SmemRouteDetect: agrees with the timing model over a sweep",
          "[rtl][smem][detect]") {
    // A deterministic sweep across the family's boundaries: XOR offsets, force
    // patterns, row mixes, rotations and partial masks. What is being gated is
    // the bit-for-bit agreement with the charge model, over shapes no single
    // idiom vector names.
    smem_tb::SmemTbRng rnd(0xC0FFEE11u);
    for (int trial = 0; trial < 4000; trial++) {
        Access a;
        a.active_mask = (trial % 4 == 0) ? (rnd() | 1u) : 0xFFFFFFFFu;
        const uint32_t base_row = rnd() % 256u;
        const uint32_t xor_v = rnd() & 31u;
        const uint32_t force_mask = rnd() & 31u;
        const uint32_t force_v = rnd() & 31u;
        const int kind = static_cast<int>(rnd() % 5u);
        for (int i = 0; i < kLanes; i++) {
            const uint32_t l = static_cast<uint32_t>(i);
            uint32_t bank = 0;
            for (int k = 0; k < 5; k++) {
                const uint32_t bit = ((force_mask >> k) & 1u) != 0u
                                         ? ((force_v >> k) & 1u)
                                         : (((l >> k) & 1u) ^
                                            ((xor_v >> k) & 1u));
                bank |= bit << k;
            }
            uint32_t row = base_row;
            switch (kind) {
                case 0: break;                              // row-uniform
                case 1: row = base_row + (l & 1u); break;   // two rows
                case 2: row = base_row + l; break;          // a row per lane
                case 3: bank = (l + 1u) & 31u; break;       // a rotation
                default: row = base_row + (rnd() % 3u); break;
            }
            a.word[static_cast<size_t>(i)] = ((row & 0x1FFFFFFu) << 5) | bank;
        }
        const Verdict v = detect(a);
        INFO("trial " << trial);
        check_against_sim(a, v);
        if (v.fast_load) check_fast_controls(a, v, true);
        if (v.fast_store) check_fast_controls(a, v, false);
    }
}
