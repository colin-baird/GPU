// tb_smem_unit — SMOKE coverage for rtl/core/smem_unit.sv, the SM-facing
// scratchpad (spec §5.7). The unit's fixed-mapping datapath is a prototype
// pending its fit result, so this suite is deliberately narrow: one vector per
// path, checked on values AND on the schedule. The adversarial ladder — SVA,
// mutation gates, lockstep against the timing model, replay — is rebuilt
// against the fit-confirmed shape.
//
// WHAT IS PINNED HERE.
//
//   * THE SCHEDULE, as spec §5.7's occupancy plus the sim's placement of each
//     observable edge inside it. For a pop at t and a service-cycle count n:
//     the port-busy predicate reads high across t+1 .. t+n+1, a SHLD with
//     dest != 0 first presents wb_valid_q at t+n+2 and HOLDS it until the take,
//     and a SHST or an x0-destined SHLD frees the port at t+n+1 with no
//     writeback ever. n has FOUR values, because load and store occupancies
//     differ: PHASES for a fast store (one service cycle per LANE PHASE),
//     PHASES + 1 for a fast load (the read network's pipeline cut), 2W + 2 for
//     a slow store and 2W + 3 for a slow load, W being the distinct-word count
//     and each election taking two cycles. At the 16-bank geometry PHASES is 2,
//     so the four counts are 2, 3, 2W + 2 and 2W + 3. The cycle checks below
//     are written against THAT, never against a conflict degree.
//   * THE FIFO'S ADMISSION DISTANCE, which is the schedule's only push-relative
//     rule: a head is poppable at push + 2, never at push + 1. The entry is
//     head-visible a cycle earlier than that, so the extra cycle is the verdict
//     sidecar's ready gate and nothing else.
//   * THE TWO SERVICE PATHS ON VALUES. A fast multi-row bijective store lands
//     each lane's word in its own bank at its own row (the write network
//     carries the row per record); a slow store drains one distinct word per
//     cycle and merges same-word lanes onto the HIGHEST-indexed lane's data,
//     the functional model's duplicate-store winner.
//   * THE WINNER OVER A CROSS-PHASE DUPLICATE. A slow election is
//     phase-agnostic — the lanes holding one word may straddle the phase
//     boundary — so the winner index is a LANE index, not a network position.
//     A tree narrowed to the position width would fold lanes 16..31 onto 0..15
//     and elect the wrong lane's data.
//   * THE ENGINE'S WRITE-NETWORK CLIENT EDGE at the default parameter: engine
//     records enter the same network the SIMT store uses, so a routed engine
//     row must land exactly where its controls say.
//
// THE REFERENCE IS THE FUNCTIONAL RULE, not the RTL: the mirror below applies
// a store in ASCENDING lane order (last write standing), drops out-of-range
// lanes, and returns zero for an inactive or out-of-range load lane — which is
// what the functional model does.
#include "catch.hpp"

#include "Vsmem_unit.h"
#include "verilated.h"

#include "smem_tb_common.h"

#include <array>
#include <cstdint>
#include <map>
#include <string>

namespace {

using smem_tb::set_field;

// Geometry, restated from spec §5.7 / smem_pkg.sv rather than read from the DUT.
constexpr int kLanes = 32;
constexpr int kBanks = 16;                 // smem_pkg::BANKS
constexpr int kPhases = kLanes / kBanks;   // smem_pkg::PHASES
constexpr uint32_t kBanksU = static_cast<uint32_t>(kBanks);
constexpr int kEntryWords = 66;            // ceil(2089 / 32)
constexpr int kRecW = 42;                  // {valid, row[8:0], data[31:0]}
constexpr int kRecRowLsb = 32;
constexpr int kRecRowW = 9;                // smem_pkg::BANK_ROW_W
constexpr int kRecValidBit = 41;
// One engine presentation is BANKS records: 16 x 42 b = 672 b = 21 words.
constexpr int kEngRecWords = 21;
constexpr uint32_t kSizeWords = 8192;      // shared_mem_size_words
constexpr int kBramLatency = 1;            // shared_mem_bram_latency_cycles

// A Catch2 failure that costs nothing on the passing path.
#define SU_CHECK(cond, msg)            \
    do {                               \
        if (!(cond)) {                 \
            FAIL(msg);                 \
        }                              \
    } while (0)

// ---------------------------------------------------------------------------
// One queued warp access (one smem_fifo_entry_t)
// ---------------------------------------------------------------------------
struct Access {
    bool is_load = true;
    uint32_t warp = 3;
    uint32_t dest = 1;
    uint32_t active_mask = 0xFFFFFFFFu;
    std::array<uint32_t, kLanes> word{};      // WORD indices, not bytes
    std::array<uint32_t, kLanes> st_data{};

    // The number of service cycles this access takes, per the four counts in
    // the header. Stated by the scenario that builds the access, so the
    // schedule check is against an expectation and not against the DUT's own
    // verdict.
    uint32_t service_cycles = 1;
};

// The FIFO's admission distance: an entry pushed at p is poppable at p + 2 and
// no earlier. The head itself is visible at p+1 (fifo_reg's registered head),
// and the routing verdict's sidecar slot is announced ready one cycle behind
// the verdict it holds, which is the second cycle. Written once here so no
// scenario hand-solves it.
constexpr int64_t kPushToPop = 2;

// The four service-cycle counts, spec §5.7's occupancy as smem_unit realizes
// it. Written once here so no scenario hand-solves one.
constexpr uint32_t kFastStoreCycles = kPhases;
constexpr uint32_t kFastLoadCycles = kPhases + 1;
constexpr uint32_t slow_store_cycles(uint32_t distinct_words) {
    return 2 * distinct_words + 2;
}
constexpr uint32_t slow_load_cycles(uint32_t distinct_words) {
    return 2 * distinct_words + 3;
}

// smem_fifo_entry_t is a packed struct, so its FIRST member occupies the most
// significant bits. Laid out from the least significant end that is:
//   st_data     [1023:0]     lane i at word i
//   lane_addr   [2047:1024]  lane i at word 32 + i
//   active_mask [2079:2048]  word 64
//   is_load     [2080]       word 65 bit 0
//   dest        [2085:2081]  word 65 bits 5:1
//   warp        [2088:2086]  word 65 bits 8:6
void pack_entry(const Access& a, uint32_t* w) {
    for (int i = 0; i < kEntryWords; i++) w[i] = 0;
    for (int i = 0; i < kLanes; i++) {
        w[i] = a.st_data[static_cast<size_t>(i)];
        w[kLanes + i] = a.word[static_cast<size_t>(i)] << 2;
    }
    w[64] = a.active_mask;
    w[65] = (a.is_load ? 1u : 0u) | ((a.dest & 0x1Fu) << 1) |
            ((a.warp & 0x7u) << 6);
}

// ---------------------------------------------------------------------------
// The scratchpad mirror: the functional rule, stated once
// ---------------------------------------------------------------------------
class Mirror {
public:
    void apply_store(const Access& a) {
        // Ascending lane order, so the highest-indexed lane of a duplicated
        // word is the write left standing.
        for (int i = 0; i < kLanes; i++) {
            if (((a.active_mask >> i) & 1u) == 0u) continue;
            const uint32_t word = a.word[static_cast<size_t>(i)];
            if (word >= kSizeWords) continue;      // dropped, no fault
            mem_[word] = a.st_data[static_cast<size_t>(i)];
        }
    }

    void write_word(uint32_t word, uint32_t value) { mem_[word] = value; }

    std::array<uint32_t, kLanes> expect_load(const Access& a) const {
        std::array<uint32_t, kLanes> out{};
        for (int i = 0; i < kLanes; i++) {
            if (((a.active_mask >> i) & 1u) == 0u) continue;   // reads zero
            const uint32_t word = a.word[static_cast<size_t>(i)];
            if (word >= kSizeWords) continue;                  // reads zero
            const auto it = mem_.find(word);
            out[static_cast<size_t>(i)] = (it == mem_.end()) ? 0u : it->second;
        }
        return out;
    }

private:
    std::map<uint32_t, uint32_t> mem_;
};

// ---------------------------------------------------------------------------
// The harness
// ---------------------------------------------------------------------------
class Unit {
public:
    Vsmem_unit dut;
    int64_t cycle = 0;

    Unit() {
        idle_inputs();
        dut.rst_n = 0;
        dut.clk = 0;
        dut.eval();
        for (int i = 0; i < 4; i++) {
            dut.clk = 0;
            dut.eval();
            dut.clk = 1;
            dut.eval();
        }
        dut.rst_n = 1;
        dut.eval();
        cycle = 0;
    }

    void idle_inputs() {
        dut.fifo_push = 0;
        for (int i = 0; i < kEntryWords; i++) dut.fifo_entry[i] = 0;
        dut.wb_take = 0;
        dut.strm_rd_en = 0;
        dut.strm_rd_addr = 0;
        dut.strm_owned_q = 0;
        dut.strm_acquire = 0;
        dut.eng_cl_en = 0;
        for (int i = 0; i < kEngRecWords; i++) dut.eng_cl_rec[i] = 0;
        dut.eng_cl_mode = 0;
        dut.eng_cl_value = 0;
        dut.eng_wr_en = 0;
        dut.eng_wr_addr = 0;
        dut.eng_wr_mask = 0;
        for (int i = 0; i < kBanks; i++) dut.eng_wr_data[i] = 0;
        dut.eng_owned_q = 0;
        dut.eng_acquire = 0;
    }

    // ---- observation, valid at the low clock phase -------------------------
    bool load_busy() const { return dut.strm_port_busy_q != 0; }
    bool store_busy() const { return dut.eng_wr_port_busy_q != 0; }
    bool busy() const { return load_busy() || store_busy(); }
    bool wb_valid() const { return dut.wb_valid_q != 0; }
    bool quiescent() const { return dut.store_path_quiescent_q != 0; }
    uint32_t wb_lane(int lane) const {
        return static_cast<uint32_t>(dut.wb_data_q[lane]);
    }

    void present() {
        dut.clk = 0;
        dut.eval();
    }
    void advance() {
        dut.clk = 1;
        dut.eval();
        cycle++;
    }
    void step() {
        present();
        advance();
    }
    void idle(int cycles) {
        for (int i = 0; i < cycles; i++) {
            idle_inputs();
            step();
        }
    }

    // Pushes one access and runs the FIFO's admission distance out. An entry
    // pushed at p is poppable at p + kPushToPop and no earlier: the head is
    // registered (visible at p+1) and its verdict's sidecar slot is announced
    // ready the cycle after that. The returned value is that pop cycle t.
    int64_t push(const Access& a) {
        idle_inputs();
        dut.fifo_push = 1;
        pack_entry(a, &dut.fifo_entry[0]);
        present();
        SU_CHECK(dut.fifo_full_q == 0, "pushed into a full SIMT queue");
        advance();
        for (int64_t i = 1; i < kPushToPop; i++) {
            idle_inputs();
            step();
        }
        return cycle;
    }

    // Runs the access's whole occupancy from its pop cycle, checking the
    // schedule on every cycle. Leaves the harness on the cycle a load result
    // first reads high (or, for a store / x0 load, the first idle cycle).
    void run_occupancy(const Access& a, int64_t pop_cycle) {
        const int64_t n = static_cast<int64_t>(a.service_cycles);
        const bool wants_wb = a.is_load && a.dest != 0;
        SU_CHECK(cycle == pop_cycle, "the harness clock left the pop cycle");
        for (int64_t t = pop_cycle; t <= pop_cycle + kBramLatency + n; t++) {
            idle_inputs();
            present();
            if (t == pop_cycle) {
                // The pop is still being staged: busy is committed at this
                // edge, so it reads low for the whole of t.
                SU_CHECK(!busy(), "cycle " << t << ": the port read busy on "
                                  "the pop cycle itself");
            } else {
                SU_CHECK(a.is_load ? load_busy() : store_busy(),
                         "cycle " << t << ": the port was not busy inside the "
                         "occupancy (pop " << pop_cycle << ", n " << n << ")");
                SU_CHECK(!wb_valid(),
                         "cycle " << t << ": a result was presented before "
                         << (pop_cycle + kBramLatency + n + 1));
            }
            advance();
        }
        // t + n + 2, where the sim's current_has_result() first reads true.
        idle_inputs();
        present();
        if (wants_wb) {
            SU_CHECK(wb_valid(), "cycle " << cycle << ": the result did not "
                     "present at pop + " << (kBramLatency + n + 1));
            SU_CHECK(load_busy(), "cycle " << cycle << ": a held result must "
                     "keep the read port busy");
        } else {
            SU_CHECK(!wb_valid(), "cycle " << cycle << ": a store or x0 load "
                     "presented a writeback");
            SU_CHECK(!busy(), "cycle " << cycle << ": the port stayed busy past "
                     "the occupancy");
        }
    }

    // Consumes a presented result. Must be called on a cycle wb_valid_q is
    // high, with the harness at the low phase.
    void take() {
        SU_CHECK(wb_valid(), "took a writeback that was not presented");
        dut.wb_take = 1;
        dut.eval();
        advance();
        idle_inputs();
    }

    // Runs one access end to end and returns a load's 32 result words.
    std::array<uint32_t, kLanes> run(const Access& a) {
        const int64_t pop = push(a);
        run_occupancy(a, pop);
        std::array<uint32_t, kLanes> out{};
        if (a.is_load && a.dest != 0) {
            for (int i = 0; i < kLanes; i++) {
                out[static_cast<size_t>(i)] = wb_lane(i);
            }
            SU_CHECK(dut.wb_dest_q == a.dest, "the writeback carried the wrong "
                     "destination register");
            SU_CHECK(dut.wb_warp_q == a.warp, "the writeback carried the wrong "
                     "warp id");
            take();
        }
        // A store's records LAND on the bank ports two cycles after the
        // service cycle that presented them — inside the write network's pipe,
        // which the occupancy does not cover. These two idle cycles are that
        // flight time, so a read-back issued after this call sees the row.
        idle(2);
        return out;
    }

    // One engine write through the write-network client edge: records in
    // SOURCE-SLOT order, plus the controls that route them to banks.
    void engine_write(uint32_t row, const std::array<uint32_t, kBanks>& data,
                      uint32_t mode, uint32_t value) {
        idle_inputs();
        dut.eng_acquire = 1;
        present();
        SU_CHECK(!store_busy(), "acquired a busy write port");
        advance();

        idle_inputs();
        dut.eng_owned_q = 1;
        dut.eng_cl_en = 1;
        dut.eng_cl_mode = static_cast<uint8_t>(mode);
        dut.eng_cl_value = static_cast<uint8_t>(value);
        for (int s = 0; s < kBanks; s++) {
            const int base = s * kRecW;
            set_field(&dut.eng_cl_rec[0], base, 32,
                      data[static_cast<size_t>(s)]);
            set_field(&dut.eng_cl_rec[0], base + kRecRowLsb, kRecRowW, row);
            set_field(&dut.eng_cl_rec[0], base + kRecValidBit, 1, 1u);
        }
        step();
        // The engine's row rides the same pipelined write network a SIMT store
        // does, so it lands two cycles after this presentation. These two idle
        // cycles are that flight time.
        idle(2);
    }
};

// A stride-1 load starting at bank row `row`: lane l reads word row*BANKS + l.
// The warp is wider than the datapath, so the access covers bank rows `row` and
// `row + 1` — one per LANE PHASE — and the identity mapping plus that
// phase-aligned split is the fast path's commonest shape.
Access row_load(uint32_t row, uint32_t dest) {
    Access a;
    a.is_load = true;
    a.dest = dest;
    a.service_cycles = kFastLoadCycles;
    for (int i = 0; i < kLanes; i++) {
        a.word[static_cast<size_t>(i)] = row * kBanksU + static_cast<uint32_t>(i);
    }
    return a;
}

void check_lanes(const std::array<uint32_t, kLanes>& got,
                 const std::array<uint32_t, kLanes>& want,
                 const std::string& what) {
    for (int i = 0; i < kLanes; i++) {
        SU_CHECK(got[static_cast<size_t>(i)] == want[static_cast<size_t>(i)],
                 what << ": lane " << i << " read "
                      << got[static_cast<size_t>(i)] << ", not "
                      << want[static_cast<size_t>(i)]);
    }
}

// A fast bijective store, taking the BIJECTIVE arm and only that arm: lane l
// stores to bank l & (BANKS-1) — all-XOR, so no two lanes of a phase share a
// bank — while the row alternates with lane bit 0, so NEITHER phase is
// row-uniform. Each phase therefore lands 16 words across two bank rows in its
// one service cycle, which only the per-record row delivery makes possible.
// The four bank rows it writes are base_row .. base_row + 3.
Access xor_store(uint32_t base_row, uint32_t tag) {
    Access a;
    a.is_load = false;
    a.dest = 0;
    a.warp = 2;
    a.service_cycles = kFastStoreCycles;
    for (int i = 0; i < kLanes; i++) {
        const uint32_t l = static_cast<uint32_t>(i);
        const uint32_t row = base_row + 2u * (l / kBanksU) + (l & 1u);
        a.word[static_cast<size_t>(i)] = row * kBanksU + (l & (kBanksU - 1u));
        a.st_data[static_cast<size_t>(i)] = tag | l;
    }
    return a;
}

// A slow store: bank = (l & (BANKS-1)) & ~1 forces bank bit 0, so lanes l and
// l + BANKS collide on one word, and the row alternates with lane bit 0, so the
// access is neither bijective nor row-uniform in any phase. 16 distinct words,
// word-serially drained, and EVERY duplicate pair straddles the phase boundary.
// It writes bank rows base_row and base_row + 1.
Access collide_store(uint32_t base_row, uint32_t tag) {
    Access a;
    a.is_load = false;
    a.dest = 0;
    a.warp = 5;
    a.service_cycles = slow_store_cycles(16u);
    for (int i = 0; i < kLanes; i++) {
        const uint32_t l = static_cast<uint32_t>(i);
        const uint32_t row = base_row + (l & 1u);
        a.word[static_cast<size_t>(i)] =
            row * kBanksU + ((l & (kBanksU - 1u)) & ~1u);
        a.st_data[static_cast<size_t>(i)] = tag | l;
    }
    return a;
}

}  // namespace

// ===========================================================================
// Reset
// ===========================================================================
TEST_CASE("SmemUnit: post-reset idle", "[rtl][smem][unit]") {
    Unit u;
    for (int i = 0; i < 8; i++) {
        u.idle_inputs();
        u.present();
        SU_CHECK(u.dut.fifo_full_q == 0, "reset: fifo_full_q set");
        SU_CHECK(u.dut.fifo_size_q == 0, "reset: fifo_size_q non-zero");
        SU_CHECK(!u.wb_valid(), "reset: wb_valid_q set");
        SU_CHECK(!u.load_busy(), "reset: strm_port_busy_q set");
        SU_CHECK(!u.store_busy(), "reset: eng_wr_port_busy_q set");
        SU_CHECK(u.quiescent(), "reset: store_path_quiescent_q clear");
        u.advance();
    }
    REQUIRE(u.cycle == 8);
}

// ===========================================================================
// The fast path
// ===========================================================================
TEST_CASE("SmemUnit: a fast load presents its rows at pop + 5",
          "[rtl][smem][unit]") {
    Unit u;
    Mirror mirror;

    // Seed one bank row through the engine's client edge, identity-routed.
    const uint32_t row = 12;
    std::array<uint32_t, kBanks> data{};
    for (int b = 0; b < kBanks; b++) {
        data[static_cast<size_t>(b)] = 0xB0000000u | static_cast<uint32_t>(b);
        mirror.write_word(row * kBanksU + static_cast<uint32_t>(b),
                          data[static_cast<size_t>(b)]);
    }
    u.engine_write(row, data, 0u, 0u);

    // The stride-1 read is fast, so it issues one bank read per LANE PHASE at
    // pop + 1 and pop + 2; the read network's cut puts each routed row at its
    // output a cycle behind its bank, so the result first reads high at
    // pop + 1 + 3 + 1. Phase 1 reads bank row 13, which the engine never wrote,
    // so its lanes read zero -- exactly what the mirror says.
    const Access load = row_load(row, 6u);
    const auto got = u.run(load);
    check_lanes(got, mirror.expect_load(load), "fast row load");
}

TEST_CASE("SmemUnit: a fast bijective store spans two rows in one cycle",
          "[rtl][smem][unit]") {
    Unit u;
    Mirror mirror;

    // The all-XOR mapping lane l -> bank l & (BANKS-1) is bijective and fast,
    // and each phase's 16 words span TWO bank rows in its one service cycle —
    // which only the per-record row delivery makes possible.
    const Access store = xor_store(40u, 0x5A000000u);
    u.run(store);
    mirror.apply_store(store);

    // All four rows read back through fast loads, two bank rows per access.
    for (uint32_t row : {40u, 42u}) {
        const Access load = row_load(row, 4u);
        const auto got = u.run(load);
        check_lanes(got, mirror.expect_load(load),
                    "read-back of row " + std::to_string(row));
    }
}

TEST_CASE("SmemUnit: an x0 load completes with no writeback",
          "[rtl][smem][unit]") {
    Unit u;
    // dest == 0: the access runs its full occupancy and frees the port at
    // pop + 1 + n with no writeback ever presented (the sim's
    // loads_dropped_x0 path). run_occupancy checks exactly that.
    const Access load = row_load(30u, 0u);
    u.run(load);

    // ...and the unit is immediately available: a successor's result arrives
    // on its own schedule, which would be impossible if the dropped load had
    // held the port.
    const Access next = row_load(30u, 9u);
    const auto got = u.run(next);
    Mirror mirror;
    check_lanes(got, mirror.expect_load(next), "successor of an x0 load");
}

// ===========================================================================
// The slow path
// ===========================================================================
TEST_CASE("SmemUnit: a force-bit multi-row store drains word-serially",
          "[rtl][smem][unit]") {
    Unit u;
    Mirror mirror;

    // The store fast path is deliberately narrowed to bijective-or-row-uniform,
    // and this access is neither, so it takes the word-serial path: 16 distinct
    // words at two cycles per election, plus the two registered delivery ranks.
    const Access store = collide_store(100u, 0xC0000000u);
    u.run(store);
    mirror.apply_store(store);

    // Lanes l and l + BANKS share a word, so the HIGHEST-indexed of the pair is
    // the write left standing (the functional model's duplicate-store winner).
    // Stated absolutely here, not only through the mirror.
    for (uint32_t l = 0; l < kBanksU; l++) {
        const uint32_t word =
            (100u + (l & 1u)) * kBanksU + (l & ~1u);
        SU_CHECK(mirror.expect_load(row_load(word / kBanksU, 1u))
                     [word % kBanksU] == (0xC0000000u | (l + kBanksU)),
                 "the high lane of the merged pair did not win at word "
                     << word);
    }

    // One access covers both bank rows the store wrote.
    const Access load = row_load(100u, 7u);
    const auto got = u.run(load);
    check_lanes(got, mirror.expect_load(load), "read-back of rows 100-101");
}

TEST_CASE("SmemUnit: a cross-phase duplicate store elects the higher lane",
          "[rtl][smem][unit]") {
    Unit u;
    Mirror mirror;

    // A slow store whose duplicate pair STRADDLES the lane phases. Three lanes
    // are active — 2 and 3 in phase 0, 19 in phase 1 — all addressing bank 2,
    // with lanes 3 and 19 on the same word. Bank bit 0 is forced (t disagrees)
    // and phase 0 spans two rows, so the access is neither bijective nor
    // row-uniform: it drains word-serially in two elections.
    //
    //   election 1  leader lane 2,  serves {2}
    //   election 2  leader lane 3,  serves {3, 19}
    //
    // The second election's winner is elected over the FULL lane index, not
    // over a network position: a tree narrowed to the bank-select width would
    // fold lane 19 onto position 3 and elect lane 3's datum. Lane 19's is what
    // must land, because the functional model applies a warp's stores in
    // ascending lane order.
    const uint32_t base_row = 200u;
    Access store;
    store.is_load = false;
    store.dest = 0;
    store.warp = 6;
    store.active_mask = (1u << 2) | (1u << 3) | (1u << 19);
    store.service_cycles = slow_store_cycles(2u);
    for (int i = 0; i < kLanes; i++) {
        const uint32_t l = static_cast<uint32_t>(i);
        const uint32_t row = base_row + (l & 1u);
        store.word[static_cast<size_t>(i)] =
            row * kBanksU + ((l & (kBanksU - 1u)) & ~1u);
        store.st_data[static_cast<size_t>(i)] = 0xD0000000u | l;
    }
    u.run(store);
    mirror.apply_store(store);

    // The merged word, stated absolutely: the phase-1 lane's datum, not the
    // phase-0 lane's.
    const uint32_t merged_word = (base_row + 1u) * kBanksU + 2u;
    SU_CHECK(mirror.expect_load(row_load(merged_word / kBanksU, 1u))
                 [merged_word % kBanksU] == 0xD0000013u,
             "the mirror does not expect the phase-1 lane to win");

    const Access load = row_load(base_row, 8u);
    const auto got = u.run(load);
    check_lanes(got, mirror.expect_load(load), "cross-phase duplicate store");
    SU_CHECK(got[static_cast<size_t>(kBanks + 2)] == 0xD0000013u,
             "the merged word does not carry lane 19's datum: read-back lane "
                 << (kBanks + 2) << " holds "
                 << got[static_cast<size_t>(kBanks + 2)]);
}

TEST_CASE("SmemUnit: a slow load broadcasts one bank word per cycle",
          "[rtl][smem][unit]") {
    Unit u;
    Mirror mirror;

    // Two words in one bank, on different rows, read by INTERLEAVED lanes so
    // both rows fall inside each lane phase: no service cycle's single shared
    // row can serve either phase, so the access is word-serial — two elections
    // at two cycles each, the two delivery ranks and the read network's cut —
    // and each election's broadcast must reach every lane carrying that word,
    // in BOTH phases.
    const uint32_t word_a = 60u * kBanksU + 9u;
    const uint32_t word_b = 61u * kBanksU + 9u;
    std::array<uint32_t, kBanks> seed{};
    for (int b = 0; b < kBanks; b++) seed[static_cast<size_t>(b)] = 0u;
    seed[9] = 0xAAAA0009u;
    u.engine_write(60u, seed, 0u, 0u);
    mirror.write_word(word_a, seed[9]);
    seed[9] = 0xBBBB0009u;
    u.engine_write(61u, seed, 0u, 0u);
    mirror.write_word(word_b, seed[9]);

    Access load;
    load.is_load = true;
    load.dest = 11;
    load.service_cycles = slow_load_cycles(2u);
    for (int i = 0; i < kLanes; i++) {
        load.word[static_cast<size_t>(i)] = ((i & 1) == 0) ? word_a : word_b;
    }
    const auto got = u.run(load);
    check_lanes(got, mirror.expect_load(load), "slow broadcast load");
}

// ===========================================================================
// FIFO admission: the verdict sidecar's ready gate
// ===========================================================================
TEST_CASE("SmemUnit: a head pops at push + 2 and not at push + 1",
          "[rtl][smem][unit]") {
    Unit u;
    Mirror mirror;

    const uint32_t row = 3;
    std::array<uint32_t, kBanks> data{};
    for (int b = 0; b < kBanks; b++) {
        data[static_cast<size_t>(b)] = 0xA0000000u | static_cast<uint32_t>(b);
        mirror.write_word(row * kBanksU + static_cast<uint32_t>(b),
                          data[static_cast<size_t>(b)]);
    }
    u.engine_write(row, data, 0u, 0u);

    // Nothing else can hold this access up: the queue is empty, the unit is
    // idle, and neither grant is held or being acquired. The only thing between
    // the push and the pop is the admission distance itself.
    const Access load = row_load(row, 5u);

    u.idle_inputs();
    u.dut.fifo_push = 1;
    pack_entry(load, &u.dut.fifo_entry[0]);
    u.present();
    SU_CHECK(u.dut.fifo_size_q == 0, "the queue was not empty at the push");
    SU_CHECK(!u.busy(), "the unit was not idle at the push");
    u.advance();
    const int64_t p = u.cycle - 1;

    // p+1: the entry is head-visible, and that alone is not enough.
    u.idle_inputs();
    u.present();
    SU_CHECK(u.dut.fifo_size_q == 1, "the pushed entry did not reach the queue");
    SU_CHECK(!u.busy(), "an occupancy started while the entry was queued");
    u.advance();

    // p+2 is the pop cycle: the entry is still queued during it (the pop
    // commits at its edge) and the port is still idle. Both readings would be
    // the OPPOSITE if the head had popped at p+1, which is the check.
    u.idle_inputs();
    u.present();
    SU_CHECK(u.dut.fifo_size_q == 1,
             "the head popped at push + 1: the queue emptied a cycle early");
    SU_CHECK(!u.busy(),
             "the head popped at push + 1: the occupancy started a cycle "
             "early");

    // ...and from there the access runs its ordinary occupancy, which pins the
    // pop at p+2 rather than later.
    u.run_occupancy(load, p + kPushToPop);
    std::array<uint32_t, kLanes> got{};
    for (int i = 0; i < kLanes; i++) got[static_cast<size_t>(i)] = u.wb_lane(i);
    check_lanes(got, mirror.expect_load(load), "admission-gated load");
}

// Two accesses of OPPOSITE verdicts, pushed on consecutive cycles: each must
// pop with its own sidecar slot's controls. A sidecar that mismatched slot to
// entry would give the second access the first's verdict, which changes both
// its occupancy length and where its words land.
namespace {

void back_to_back_case(bool fast_first) {
    Unit u;
    Mirror mirror;

    const Access first = fast_first ? xor_store(40u, 0x5A000000u)
                                    : collide_store(100u, 0xC0000000u);
    const Access second = fast_first ? collide_store(100u, 0xC0000000u)
                                     : xor_store(40u, 0x5A000000u);

    u.idle_inputs();
    u.dut.fifo_push = 1;
    pack_entry(first, &u.dut.fifo_entry[0]);
    u.present();
    SU_CHECK(u.dut.fifo_full_q == 0, "pushed into a full SIMT queue");
    u.advance();
    const int64_t p = u.cycle - 1;

    u.idle_inputs();
    u.dut.fifo_push = 1;
    pack_entry(second, &u.dut.fifo_entry[0]);
    u.present();
    SU_CHECK(u.dut.fifo_full_q == 0, "pushed into a full SIMT queue");
    u.advance();

    const int64_t pop_first = p + kPushToPop;
    u.idle_inputs();
    u.present();
    SU_CHECK(u.cycle == pop_first, "the harness clock left the first pop cycle");
    SU_CHECK(u.dut.fifo_size_q == 2, "both entries did not queue");
    u.run_occupancy(first, pop_first);

    // A successor pops on the first cycle the port reads free, which is where
    // run_occupancy leaves the harness. Its own admission distance elapsed long
    // ago, so nothing else moves it.
    const int64_t pop_second =
        pop_first + kBramLatency + static_cast<int64_t>(first.service_cycles) + 1;
    SU_CHECK(u.cycle == pop_second,
             "the successor's pop cycle is " << u.cycle << ", not "
                                             << pop_second);
    SU_CHECK(u.dut.fifo_size_q == 1, "the successor left the queue early");
    u.run_occupancy(second, pop_second);
    u.idle(2);      // the write network's flight time

    mirror.apply_store(first);
    mirror.apply_store(second);
    for (uint32_t row : {40u, 42u, 100u}) {
        const Access load = row_load(row, 7u);
        const auto got = u.run(load);
        check_lanes(got, mirror.expect_load(load),
                    "read-back of row " + std::to_string(row));
    }
}

}  // namespace

TEST_CASE("SmemUnit: back-to-back pushes each pop with their own verdict",
          "[rtl][smem][unit]") {
    back_to_back_case(true);
    back_to_back_case(false);
}

// ===========================================================================
// The engine's write-network client edge
// ===========================================================================
TEST_CASE("SmemUnit: a routed engine write lands where its controls say",
          "[rtl][smem][unit]") {
    Unit u;
    Mirror mirror;

    // All-XOR by 3: source slot s lands in bank s ^ 3. Nothing else in the
    // unit knows the engine's routing, so a network that ignored the client's
    // controls would land the identity and fail here.
    const uint32_t row = 77;
    const uint32_t value = 3;
    std::array<uint32_t, kBanks> data{};
    for (int s = 0; s < kBanks; s++) {
        data[static_cast<size_t>(s)] =
            0xE0000000u | static_cast<uint32_t>(s);
        const uint32_t bank =
            smem_tb::smem_routed_bank(static_cast<uint32_t>(s), 0u, value);
        mirror.write_word(row * kBanksU + bank, data[static_cast<size_t>(s)]);
    }
    u.engine_write(row, data, 0u, value);

    const Access load = row_load(row, 12u);
    const auto got = u.run(load);
    check_lanes(got, mirror.expect_load(load), "routed engine row");
}
