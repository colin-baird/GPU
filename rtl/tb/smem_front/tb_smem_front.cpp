// Smoke TB for smem_front (rtl/core/smem_front.sv): the shared-memory front
// end — `lsu_cluster`'s AGU beat/meta push face (spec §5.1) assembled into one
// `smem_pkg::smem_fifo_entry_t` on `smem_unit`'s queue push face (§5.7).
//
// SMOKE tier only (rtl/CLAUDE.md's settle-first rule: the integration shims are
// in their exploration window, so the directed L1 + SVA ladder is owed at
// settle).
//
// Every expectation below is hand-derived from three documents and never from
// the DUT or the simulator:
//   * `lsu_agen`'s BEAT record packing — lane j of a beat at [32j +: 32] of the
//     address half, the store half repeating the same lane order one
//     BEAT_LANES*WORD_W offset up — and its META packing table (mask [31:0],
//     signed [32], size [34:33], is_store [35], dest [40:36], warp [43:41]).
//   * `lsu_agen`'s ORDERING INVARIANT: the meta record is presented on the SAME
//     CYCLE as the entry's FINAL beat push, so a visible meta implies its beats
//     are already queued (spec §5.1's RTL note).
//   * `smem_pkg::smem_fifo_entry_t`'s field order, packed MSB-first:
//     st_data [1023:0], lane_addr [2047:1024], active_mask [2079:2048],
//     is_load [2080], dest [2085:2081], warp [2088:2086].
//
// The four contract points the arms below exist to pin:
//
//   1. THE PUSH LANDS ON THE META CYCLE. The sim's boundary is entry-granular
//      — one whole `AddrGenFIFOEntry` pushed on one cycle — so the RTL must
//      push on the cycle the meta is visible and add no cycle of its own.
//   2. THE ASSEMBLY IS COMPLETE AND ORDERED. All 32 lane addresses and all 32
//      store words land in lane order, with the OLDEST beat as lanes 0..7 and
//      the live one as lanes 24..31; a chain that ran backwards would still
//      push on the right cycle.
//   3. THE DIRECTION INVERTS. `smem_fifo_entry_t` carries `is_load`, the AGU's
//      meta carries `is_store`; and the meta's size/signed fields have no
//      scratchpad meaning (§2.4's scratchpad pair is word-only).
//   4. THE ENTRY GATE COUNTS FROM THE FIRST BEAT. `lsu_agen` accepts its next
//      operation on the same cycle its previous meta lands, so an entry must
//      be counted before its meta pushes — counting on the meta alone would
//      admit one entry too many into a queue that only has room for one.
#include "catch.hpp"

#include "Vsmem_front.h"
#include "smem_tb_common.h"
#include "verilated.h"

#include <array>
#include <cstdint>

namespace {

constexpr int kLanes = 32;
constexpr int kBeatLanes = 8;
constexpr int kBeats = kLanes / kBeatLanes;
constexpr int kBeatWords = 16;   // 512-bit beat record as 32-bit words
constexpr int kEntryWords = 66;  // 2089-bit entry, likewise
constexpr int kFifoDepth = 4;    // smem_pkg::FIFO_DEPTH

// The meta record's field positions (header table).
constexpr int kMetaMaskLsb = 0;
constexpr int kMetaSignedLsb = 32;
constexpr int kMetaSizeLsb = 33;
constexpr int kMetaStoreLsb = 35;
constexpr int kMetaDestLsb = 36;
constexpr int kMetaWarpLsb = 41;

uint64_t pack_meta(uint32_t warp, uint32_t dest, bool is_store, uint32_t size,
                   bool is_signed, uint32_t mask) {
    uint64_t m = 0;
    m |= static_cast<uint64_t>(mask) << kMetaMaskLsb;
    m |= static_cast<uint64_t>(is_signed ? 1u : 0u) << kMetaSignedLsb;
    m |= static_cast<uint64_t>(size & 0x3u) << kMetaSizeLsb;
    m |= static_cast<uint64_t>(is_store ? 1u : 0u) << kMetaStoreLsb;
    m |= static_cast<uint64_t>(dest & 0x1Fu) << kMetaDestLsb;
    m |= static_cast<uint64_t>(warp & 0x7u) << kMetaWarpLsb;
    return m;
}

// One warp access, as the AGU would emit it: 32 lane addresses and 32 store
// words, split into `kBeats` beat records.
struct Access {
    uint32_t warp = 0;
    uint32_t dest = 0;
    bool is_store = false;
    uint32_t mask = 0xFFFF'FFFFu;
    std::array<uint32_t, kLanes> addr{};
    std::array<uint32_t, kLanes> data{};
};

Access make_access(uint32_t warp, uint32_t dest, bool is_store, uint32_t mask,
                   uint32_t seed) {
    Access a;
    a.warp = warp;
    a.dest = dest;
    a.is_store = is_store;
    a.mask = mask;
    for (int l = 0; l < kLanes; l++) {
        a.addr[static_cast<size_t>(l)] =
            seed + static_cast<uint32_t>(l) * 4u;
        a.data[static_cast<size_t>(l)] =
            (seed ^ 0x5A5A'0000u) + static_cast<uint32_t>(l) * 0x0101u;
    }
    return a;
}

class Bench {
public:
    Vsmem_front dut;

    Bench() {
        idle();
        dut.rst_n = 0;
        tick();
        tick();
        dut.rst_n = 1;
        dut.eval();
    }

    void idle() {
        dut.s_beat_push_q = 0;
        dut.s_meta_push_q = 0;
        dut.s_meta_data_q = 0xFFF'FFFF'FFFFull;  // poison
        for (int i = 0; i < kBeatWords; i++) {
            dut.s_beat_data_q[i] = 0xDEAD'0000u + static_cast<uint32_t>(i);
        }
        dut.fifo_size_q = 0;
    }

    void tick() {
        dut.clk = 0;
        dut.eval();
        dut.clk = 1;
        dut.eval();
    }

    void drive_beat(const Access& a, int beat) {
        for (int l = 0; l < kBeatLanes; l++) {
            const size_t lane = static_cast<size_t>(beat * kBeatLanes + l);
            dut.s_beat_data_q[l] = a.addr[lane];
            dut.s_beat_data_q[kBeatLanes + l] = a.data[lane];
        }
        dut.s_beat_push_q = 1;
    }

    // Field reads out of the pushed entry, by the packed-struct layout.
    uint32_t entry_addr(int lane) const {
        return smem_tb::get_field(&dut.fifo_entry[0], 1024 + lane * 32, 32);
    }
    uint32_t entry_data(int lane) const {
        return smem_tb::get_field(&dut.fifo_entry[0], lane * 32, 32);
    }
    uint32_t entry_mask() const {
        return smem_tb::get_field(&dut.fifo_entry[0], 2048, 32);
    }
    uint32_t entry_is_load() const {
        return smem_tb::get_field(&dut.fifo_entry[0], 2080, 1);
    }
    uint32_t entry_dest() const {
        return smem_tb::get_field(&dut.fifo_entry[0], 2081, 5);
    }
    uint32_t entry_warp() const {
        return smem_tb::get_field(&dut.fifo_entry[0], 2086, 3);
    }

    void check_entry(const Access& a) {
        CHECK(dut.fifo_push == 1);
        CHECK(entry_warp() == a.warp);
        CHECK(entry_dest() == a.dest);
        CHECK(entry_is_load() == (a.is_store ? 0u : 1u));
        CHECK(entry_mask() == a.mask);
        for (int l = 0; l < kLanes; l++) {
            INFO("lane " << l);
            CHECK(entry_addr(l) == a.addr[static_cast<size_t>(l)]);
            CHECK(entry_data(l) == a.data[static_cast<size_t>(l)]);
        }
    }

    // Walks one whole access through the face: BEATS beat pushes, the meta on
    // the cycle of the LAST one, with `gap` idle cycles between beats.
    void run_access(const Access& a, int gap = 0) {
        for (int beat = 0; beat < kBeats; beat++) {
            idle();
            drive_beat(a, beat);
            if (beat == kBeats - 1) {
                dut.s_meta_push_q = 1;
                dut.s_meta_data_q = pack_meta(a.warp, a.dest, a.is_store,
                                              /*size=*/2, /*is_signed=*/false,
                                              a.mask);
            }
            dut.eval();
            if (beat == kBeats - 1) {
                check_entry(a);
            } else {
                CHECK(dut.fifo_push == 0);
            }
            tick();
            for (int g = 0; g < gap; g++) {
                idle();
                dut.eval();
                CHECK(dut.fifo_push == 0);
                tick();
            }
        }
        idle();
        dut.eval();
    }
};

}  // namespace

TEST_CASE("smem_front: reset leaves the gate open and the push idle",
          "[rtl][smem_front]") {
    Bench b;
    CHECK(b.dut.s_entry_free_q == 1);
    CHECK(b.dut.fifo_push == 0);
    for (int i = 0; i < 4; i++) {
        b.idle();
        b.dut.eval();
        CHECK(b.dut.fifo_push == 0);
        CHECK(b.dut.s_entry_free_q == 1);
        b.tick();
    }
}

TEST_CASE("smem_front: a four-beat SHST assembles on the meta cycle",
          "[rtl][smem_front]") {
    Bench b;
    const Access st = make_access(/*warp=*/5, /*dest=*/0, /*is_store=*/true,
                                  0xFFFF'FFFFu, 0x0001'0000u);
    b.run_access(st);
}

TEST_CASE("smem_front: a four-beat SHLD assembles, direction inverted",
          "[rtl][smem_front]") {
    Bench b;
    // The meta carries is_store; the entry carries is_load. A shim that
    // forwarded the bit rather than inverting it would turn every load into a
    // store at the scratchpad.
    const Access ld = make_access(/*warp=*/2, /*dest=*/19, /*is_store=*/false,
                                  0x0000'FFFFu, 0x0002'0000u);
    b.run_access(ld);
}

TEST_CASE("smem_front: beats separated by idle cycles still assemble",
          "[rtl][smem_front]") {
    Bench b;
    // The chain advances only on `s_beat_push_q`, so an AGU pausing between
    // beats (or the global face's beats interleaving on the OTHER push face)
    // must not disturb it.
    const Access a = make_access(3, 7, false, 0xAAAA'AAAAu, 0x0003'0000u);
    b.run_access(a, /*gap=*/2);
}

TEST_CASE("smem_front: back-to-back entries each assemble whole",
          "[rtl][smem_front]") {
    Bench b;
    const Access first = make_access(1, 4, false, 0xFFFF'FFFFu, 0x0004'0000u);
    const Access second = make_access(6, 0, true, 0x0F0F'0F0Fu, 0x0005'0000u);
    const Access third = make_access(0, 31, false, 0x8000'0001u, 0x0006'0000u);
    b.run_access(first);
    b.run_access(second);
    b.run_access(third);
}

TEST_CASE("smem_front: the entry gate counts the in-assembly entry",
          "[rtl][smem_front]") {
    Bench b;
    // The queue holds DEPTH-2 committed entries, so ONE more may be admitted.
    b.idle();
    b.dut.fifo_size_q = kFifoDepth - 2;
    b.dut.eval();
    b.tick();
    b.idle();
    b.dut.fifo_size_q = kFifoDepth - 2;
    b.dut.eval();
    CHECK(b.dut.s_entry_free_q == 1);

    // The first beat of an entry opens it. From the following cycle the gate
    // must count it: committed (DEPTH-2) + in-assembly (1) = DEPTH-1, still
    // one short of full.
    b.dut.s_beat_push_q = 1;
    b.dut.eval();
    b.tick();
    b.idle();
    b.dut.fifo_size_q = kFifoDepth - 2;
    b.dut.eval();
    CHECK(b.dut.s_entry_free_q == 1);

    // With one MORE committed entry the same in-assembly entry fills the
    // queue, and the gate must close BEFORE that entry's meta ever pushes —
    // the whole point of first-beat accounting.
    b.dut.fifo_size_q = kFifoDepth - 1;
    b.dut.eval();
    b.tick();
    b.idle();
    b.dut.fifo_size_q = kFifoDepth - 1;
    b.dut.eval();
    CHECK(b.dut.s_entry_free_q == 0);
}

TEST_CASE("smem_front: the gate closes on the cycle after the first beat",
          "[rtl][smem_front]") {
    Bench b;
    // The tightest statement of first-beat accounting: with the queue already
    // holding DEPTH-1, the entry whose first beat pushes on THIS cycle fills
    // it, and the gate must be closed on the very next cycle — the earliest
    // cycle `lsu_agen` could read it for its next operation. A gate counting
    // the entry only from the following cycle's committed flag would still
    // read open here and admit one operation too many.
    b.idle();
    b.dut.fifo_size_q = kFifoDepth - 1;
    b.dut.s_beat_push_q = 1;
    b.dut.eval();
    CHECK(b.dut.fifo_push == 0);
    b.tick();

    b.idle();
    b.dut.fifo_size_q = kFifoDepth - 1;
    b.dut.eval();
    CHECK(b.dut.s_entry_free_q == 0);
}

TEST_CASE("smem_front: the meta cycle itself counts its own entry",
          "[rtl][smem_front]") {
    Bench b;
    // On the meta cycle the entry leaves the assembly and enters the queue,
    // and `fifo_size_q` does not yet show it. The gate must count it exactly
    // once across that boundary rather than dropping it for a cycle.
    b.idle();
    b.dut.fifo_size_q = kFifoDepth - 1;
    b.dut.s_beat_push_q = 1;
    b.dut.s_meta_push_q = 1;
    b.dut.s_meta_data_q = pack_meta(0, 0, true, 2, false, 0xFFFF'FFFFu);
    b.dut.eval();
    CHECK(b.dut.fifo_push == 1);
    b.tick();

    b.idle();
    b.dut.fifo_size_q = kFifoDepth - 1;  // the push has not committed yet
    b.dut.eval();
    CHECK(b.dut.s_entry_free_q == 0);

    // Once the queue drains the gate reopens.
    b.dut.fifo_size_q = 0;
    b.dut.eval();
    b.tick();
    b.idle();
    b.dut.fifo_size_q = 0;
    b.dut.eval();
    CHECK(b.dut.s_entry_free_q == 1);
}

TEST_CASE("smem_front: fifo_push is exactly the meta push",
          "[rtl][smem_front]") {
    Bench b;
    const Access a = make_access(4, 11, false, 0xFFFF'FFFFu, 0x0007'0000u);
    int pushes = 0;
    for (int beat = 0; beat < kBeats; beat++) {
        b.idle();
        b.drive_beat(a, beat);
        if (beat == kBeats - 1) {
            b.dut.s_meta_push_q = 1;
            b.dut.s_meta_data_q =
                pack_meta(a.warp, a.dest, a.is_store, 2, false, a.mask);
        }
        b.dut.eval();
        pushes += (b.dut.fifo_push != 0) ? 1 : 0;
        b.tick();
    }
    b.idle();
    b.dut.eval();
    pushes += (b.dut.fifo_push != 0) ? 1 : 0;
    CHECK(pushes == 1);
}
