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
//     broadcast, rotation, per-phase row split, within-phase row straddle,
//     force-bit multi-row), so a shared mistake in the two implementations is
//     still visible where the idiom's verdict is obvious.
//
// WHAT THE CONTROLS ARE CHECKED AGAINST. A verdict is only useful if the mode
// and value bits it emits actually route the mapping, so every fast vector is
// replayed through the network rule — for the delivered position of each
// active lane — rather than compared against a second copy of the detector's
// own folds. A detector that answered "fast" with wrong controls would pass a
// verdict-only test and corrupt every access.
//
// THE DUT EMITS THE FOLDS, NOT THE VERDICT. The final combine belongs to the
// consumer's next cycle (smem_unit's sidecar arm), so combine() below restates
// it once — mirroring smem_unit's arm-cycle equations — and everything after
// that point tests the verdict exactly as before.
#include "catch.hpp"

#include "Vsmem_route_detect.h"
#include "verilated.h"

#include "gpu_sim/timing/shared_memory_unit.h"

#include "smem_tb_common.h"

#include <array>
#include <cstdint>
#include <string>

namespace {

using smem_tb::get_field;
using smem_tb::set_field;

constexpr int kLanes = 32;
constexpr int kBanks = 16;                 // smem_pkg::BANKS
constexpr int kPhases = kLanes / kBanks;   // smem_pkg::PHASES
constexpr int kStages = 4;                 // smem_pkg::NET_STAGES
constexpr int kRowW = 9;                   // smem_pkg::BANK_ROW_W
constexpr int kWidxW = 30;
constexpr int kHiW = 26;                   // smem_pkg::WORD_HI_W
constexpr uint32_t kBankMask = kBanks - 1u;
constexpr uint32_t kRowMask = (1u << kRowW) - 1u;
constexpr uint32_t kCtrlMask = (1u << kStages) - 1u;
constexpr uint32_t kSizeWords = 8192;      // shared_mem_size_words

// The row and range verdicts are PER LANE PHASE: the read side drives one
// shared row address per service cycle, so uniformity is required within a
// phase and a phase may name a different row from its neighbour (spec §5.7).
struct Verdict {
    bool fast_load = false;
    bool fast_store = false;
    uint32_t mode = 0;
    uint32_t value = 0;
    std::array<uint32_t, kPhases> shared_row{};
    std::array<bool, kPhases> shared_oob{};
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
    // smem_route_partial_t is a packed struct, so its FIRST member occupies
    // the most significant bits: t_dis[83:80], bank_dis[79:76],
    // hi_dis[75:24] (phase p at [24 + p*26 +: 26]), value[23:20],
    // shared_row[19:2] (phase p at [2 + p*9 +: 9]), shared_oob[1:0].
    constexpr int kOobLsb = 0;
    constexpr int kRowLsb = kOobLsb + kPhases;
    constexpr int kValueLsb = kRowLsb + kPhases * kRowW;
    constexpr int kHiDisLsb = kValueLsb + kStages;
    constexpr int kBankDisLsb = kHiDisLsb + kPhases * kHiW;
    constexpr int kTDisLsb = kBankDisLsb + kStages;
    const uint32_t* raw = &dut.partial[0];
    for (int p = 0; p < kPhases; p++) {
        v.shared_oob[static_cast<size_t>(p)] =
            get_field(raw, kOobLsb + p, 1) != 0u;
        v.shared_row[static_cast<size_t>(p)] =
            get_field(raw, kRowLsb + p * kRowW, kRowW) & kRowMask;
    }
    v.value = get_field(raw, kValueLsb, kStages) & kCtrlMask;

    // The consumer's arm-cycle combine, restated once (smem_unit.sv's
    // arm_routable / arm_row_uniform / arm_fast_load / arm_fast_store and its
    // mode == t_dis). The DUT hands back the folds; the verdict every check
    // below reads is what a cycle of AND/OR makes of them — including the
    // OR-reduction of each phase's RAW row fold, which lives on the consumer's
    // side of the rank.
    const uint32_t t_dis = get_field(raw, kTDisLsb, kStages) & kCtrlMask;
    const uint32_t bank_dis = get_field(raw, kBankDisLsb, kStages) & kCtrlMask;
    bool row_uniform = true;
    for (int p = 0; p < kPhases; p++) {
        if (get_field(raw, kHiDisLsb + p * kHiW, kHiW) != 0u) {
            row_uniform = false;
        }
    }
    const bool routable = (t_dis & bank_dis) == 0u;
    v.mode = t_dis;
    v.fast_load = routable && row_uniform;
    v.fast_store = (t_dis == 0u) || v.fast_load;
    return v;
}

// Every check a fast verdict owes, run against the access itself.
void check_fast_controls(const Access& access, const Verdict& v,
                         bool is_load) {
    for (int i = 0; i < kLanes; i++) {
        if (((access.active_mask >> i) & 1u) == 0u) continue;
        const uint32_t word = access.word[static_cast<size_t>(i)];
        const uint32_t bank = word & kBankMask;
        // Lane i rides NETWORK POSITION i & (BANKS-1) on its own phase's
        // service cycle, and the controls are shared across the phases.
        const uint32_t pos = static_cast<uint32_t>(i) & kBankMask;
        const size_t phase = static_cast<size_t>(i) / kBanks;
        INFO("lane " << i);
        REQUIRE(smem_tb::smem_routed_bank(pos, v.mode, v.value) == bank);
        if (is_load) {
            // The load path reads ONE row on every bank per service cycle, so
            // this lane's phase must carry this lane's row and range verdict.
            REQUIRE(v.shared_row[phase] == ((word >> kStages) & kRowMask));
            REQUIRE(v.shared_oob[phase] == (word >= kSizeWords));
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
    // lane l -> bank (l + 1) & (BANKS-1). Adding is not XORing:
    // t(l) = bank ^ (l & (BANKS-1)) disagrees on the carry bits, and so does
    // bank, so the mapping is unroutable in both directions.
    expect("rotate by one",
           make([](uint32_t l) { return 64u * 32u + ((l + 1u) & 31u); }), false,
           false);
}

TEST_CASE("SmemRouteDetect: phases naming different rows are still fast",
          "[rtl][smem][detect]") {
    // word = 16 + l: stride-1 across the warp, which spans TWO bank rows —
    // but the split falls exactly on the phase boundary, so each phase is
    // row-uniform on its own. The read side drives row 1 on phase 0's service
    // cycle and row 2 on phase 1's, and the access is fast in BOTH directions.
    // This is the shape that separates the per-phase row rule from a
    // whole-warp one, which would call it load-slow.
    const Access a = make([](uint32_t l) { return 16u + l; });
    const Verdict v = detect(a);
    check_against_sim(a, v);
    REQUIRE(v.fast_load);
    REQUIRE(v.fast_store);
    REQUIRE(v.mode == 0u);          // all-XOR: no bit forces
    REQUIRE(v.shared_row[0] == 1u);
    REQUIRE(v.shared_row[1] == 2u);
    check_fast_controls(a, v, true);
    check_fast_controls(a, v, false);
}

TEST_CASE("SmemRouteDetect: rows differing WITHIN a phase are load-slow",
          "[rtl][smem][detect]") {
    // bank = l & (BANKS-1) — all-XOR bijective, so the store's bijective arm
    // carries a row per lane and is fast — while the row alternates with lane
    // bit 0, so neither phase is row-uniform. The one shared row address a
    // service cycle drives cannot serve both, so the load is word-serial.
    const Access a =
        make([](uint32_t l) { return 16u * (l & 1u) + (l & kBankMask); });
    const Verdict v = detect(a);
    check_against_sim(a, v);
    REQUIRE(!v.fast_load);
    REQUIRE(v.fast_store);
    REQUIRE(v.mode == 0u);
    check_fast_controls(a, v, false);
}

TEST_CASE("SmemRouteDetect: a force-bit multi-row store is slow",
          "[rtl][smem][detect]") {
    // bank = (l & (BANKS-1)) & ~1: bank bit 0 is always 0, a FORCED bit, so
    // lanes 2k and 2k+1 of one phase collide on a bank — while the ROW
    // alternates with lane bit 0, so the colliding pair does not even share a
    // row. The store fast path is deliberately narrowed to
    // bijective-or-row-uniform, so this takes the word-serial path in both
    // directions — the narrowing that keeps a collision-group row compare out
    // of the detector.
    const Access a = make([](uint32_t l) {
        return 16u * (l & 1u) + ((l & kBankMask) & ~1u);
    });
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
    REQUIRE(v.shared_oob[0]);
    REQUIRE(v.shared_oob[1]);

    // In range, and the same shape: the verdict must not fire on an address
    // that merely has high row bits.
    const Access b = make([](uint32_t) { return kSizeWords - 32u + 5u; });
    const Verdict vb = detect(b);
    check_against_sim(b, vb);
    REQUIRE(vb.fast_load);
    REQUIRE(!vb.shared_oob[0]);
    REQUIRE(!vb.shared_oob[1]);
    for (int p = 0; p < kPhases; p++) {
        REQUIRE(vb.shared_row[static_cast<size_t>(p)] ==
                (((kSizeWords - 32u + 5u) >> kStages) & kRowMask));
    }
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
        const uint32_t base_row = rnd() % 512u;
        const uint32_t xor_v = rnd() & kCtrlMask;
        const uint32_t force_mask = rnd() & kCtrlMask;
        const uint32_t force_v = rnd() & kCtrlMask;
        const int kind = static_cast<int>(rnd() % 6u);
        for (int i = 0; i < kLanes; i++) {
            const uint32_t l = static_cast<uint32_t>(i);
            uint32_t bank = 0;
            for (int k = 0; k < kStages; k++) {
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
                case 3: bank = (l + 1u) & kBankMask; break; // a rotation
                // A row per PHASE: uniform inside each service cycle and
                // different across them -- the shape the per-phase rule
                // accepts and a whole-warp rule would reject.
                case 4: row = base_row + (l / kBanks); break;
                default: row = base_row + (rnd() % 3u); break;
            }
            a.word[static_cast<size_t>(i)] =
                ((row & 0x3FFFFFFu) << kStages) | bank;
        }
        const Verdict v = detect(a);
        INFO("trial " << trial);
        check_against_sim(a, v);
        if (v.fast_load) check_fast_controls(a, v, true);
        if (v.fast_store) check_fast_controls(a, v, false);
    }
}
