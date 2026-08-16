// Smoke TB for the P43 issue pair (rtl/core/warp_scheduler.sv +
// rtl/core/scoreboard.sv, wired by tb/warp_scheduler/ws_sb_pair.sv): the §4.3
// issue stage — the loose round-robin scan and its gate order, the issue
// bookkeeping (spacing countdowns, the binding writeback bitmap, the four
// occupancy gates, the SHLD reservation), the §4.9 barrier, the §4.3 branch
// shadow, the §4.8.1 fault arms and the per-warp side state.
//
// SMOKE tier only (rtl/CLAUDE.md's settle-first rule: the pair is in its
// exploration window, so the directed L1 + SVA ladder is owed at settle).
//
// EVERY EXPECTATION BELOW IS HAND-DERIVED FROM THE SPEC — §4.3's gate list and
// issue bookkeeping, §4.7's offset table and x0 rule, §4.9's barrier, §8's set
// / clear / counter rules, §2.5's TMEMBASE, §2.7.1's copy shape, §5.7's
// store-drain obligation on the barrier release — and never from reading
// `warp_scheduler.sv`'s logic, never from the C++ simulator's
// `WarpScheduler`. The cycle arithmetic is written out at each arm so a
// reader can re-derive it from the spec text alone.
//
// The contract points these arms exist to pin:
//
//   1. ONE ISSUE PER CYCLE, PRESENTED AT N+1. A decision taken during cycle N
//      shows on the issue face during N+1 and the buffer pop pulses during N.
//   2. THE GATE ORDER IS THE SPEC'S. Each gate class is driven at least once
//      and identified by its own diagnostic code, so a reordered conjunction
//      shows up as the wrong code even when eligibility agrees.
//   3. LOOSE ROUND ROBIN. The pointer advances every non-frozen cycle
//      regardless of what issued (or whether anything did), and the scan
//      takes the FIRST eligible warp from the pointer, not the pointer's warp.
//   4. THE BITMAP IS BINDING AND ITS OFFSETS ARE §4.7'S. A second op whose
//      predicted writeback cycle is already claimed is refused — including
//      the divide-vs-ALU case 271 cycles apart, which is the only pair of
//      units whose offsets can collide at all.
//   5. THE FREEZE IS TOTAL AND THE SCOREBOARD IS OUTSIDE IT. On a stalled
//      cycle nothing in the scheduler moves and the issue face holds, while
//      the scoreboard's completion decrements land on schedule — the two
//      interactions (wb_stall × barrier, wb_stall × counter-decrement) that
//      no simulator test covers.
//   6. §8's SET RULE, INCLUDING THE ONE SUPPRESSION. `has_rd && rd != 0`,
//      minus a fully inactive GLOBAL LOAD — whose outstanding-LSU count is
//      still taken, because its entry-retire will still release it.
#include "catch.hpp"

#include "Vws_sb_pair.h"
#include "dispatch_tb_common.h"
#include "verilated.h"

#include <cstdint>
#include <cstring>

using dispatch_tb::Unit;

namespace {

constexpr int kNumWarps = 8;
constexpr int kEntW = 109;
constexpr int kEntWords = 28;  // ceil(8 * 109 / 32)

// ---- issue_pkg::issue_outcome_e, restated by value -------------------------
enum Outcome : uint32_t {
    ISO_INACTIVE = 0,
    ISO_BUFFER_EMPTY = 1,
    ISO_BRANCH_SHADOW = 2,
    ISO_SCOREBOARD = 3,
    ISO_UNIT_BUSY_ALU = 4,
    ISO_UNIT_BUSY_MULTIPLY = 5,
    ISO_UNIT_BUSY_DIVIDE = 6,
    ISO_UNIT_BUSY_SFU = 7,
    ISO_UNIT_BUSY_LDST = 8,
    ISO_LSU_OUTSTANDING = 9,
    ISO_UNIT_BUSY_TENSOR = 10,
    ISO_UNIT_BUSY_COPY = 11,
    ISO_AT_BARRIER = 12,
    ISO_AT_TWAIT = 13,
    ISO_AT_CPWAIT = 14,
    ISO_TMEM_PORT_PARITY = 15,
    ISO_READY_NOT_SELECTED = 16,
    ISO_ISSUED = 17
};

// ---- issue_pkg::ib_entry_t field offsets (LSB first) -----------------------
// The struct is declared MSB-first: pc, unit, op, has_rd, rd, rs1, rs2, imm,
// predicted_taken, then the fifteen class flags. Bit 0 is therefore the LAST
// declared field.
enum : int {
    kBIsShared = 0,
    kBIsStore = 1,
    kBIsLoad = 2,
    kBIsTmemrd = 3,
    kBIsCpshape = 4,
    kBIsCpasync = 5,
    kBIsTensorWriter = 6,
    kBShadowSetting = 7,
    kBIsEcall = 8,
    kBIsInvalid = 9,
    kBIsEbreak = 10,
    kBIsTmembase = 11,
    kBIsCpwait = 12,
    kBIsTwait = 13,
    kBIsBarrier = 14,
    kBPredTaken = 15,
    kBImm = 16,
    kBRs2 = 48,
    kBRs1 = 53,
    kBRd = 58,
    kBHasRd = 63,
    kBOp = 64,
    kBUnit = 74,
    kBPc = 77
};

struct Entry {
    uint32_t pc = 0;
    Unit unit = Unit::kAlu;
    uint32_t op = 0;
    bool has_rd = false;
    uint32_t rd = 0;
    uint32_t rs1 = 0;
    uint32_t rs2 = 0;
    uint32_t imm = 0;
    bool predicted_taken = false;
    bool is_barrier = false;
    bool is_twait = false;
    bool is_cpwait = false;
    bool is_tmembase = false;
    bool is_ebreak = false;
    bool is_invalid = false;
    bool is_ecall = false;
    bool shadow_setting = false;
    bool is_tensor_writer = false;
    bool is_cpasync = false;
    bool is_cpshape = false;
    bool is_tmemrd = false;
    bool is_load = false;
    bool is_store = false;
    bool is_shared = false;
};

void put_bits(uint32_t* words, int lsb, int width, uint64_t value) {
    for (int i = 0; i < width; i++) {
        const int bit = lsb + i;
        const uint32_t m = 1u << (bit % 32);
        if ((value >> i) & 1u) {
            words[bit / 32] |= m;
        } else {
            words[bit / 32] &= ~m;
        }
    }
}

void pack_entry(uint32_t* words, int warp, const Entry& e) {
    const int b = warp * kEntW;
    put_bits(words, b + kBPc, 32, e.pc);
    put_bits(words, b + kBUnit, 3, static_cast<uint32_t>(e.unit));
    put_bits(words, b + kBOp, 10, e.op);
    put_bits(words, b + kBHasRd, 1, e.has_rd);
    put_bits(words, b + kBRd, 5, e.rd);
    put_bits(words, b + kBRs1, 5, e.rs1);
    put_bits(words, b + kBRs2, 5, e.rs2);
    put_bits(words, b + kBImm, 32, e.imm);
    put_bits(words, b + kBPredTaken, 1, e.predicted_taken);
    put_bits(words, b + kBIsBarrier, 1, e.is_barrier);
    put_bits(words, b + kBIsTwait, 1, e.is_twait);
    put_bits(words, b + kBIsCpwait, 1, e.is_cpwait);
    put_bits(words, b + kBIsTmembase, 1, e.is_tmembase);
    put_bits(words, b + kBIsEbreak, 1, e.is_ebreak);
    put_bits(words, b + kBIsInvalid, 1, e.is_invalid);
    put_bits(words, b + kBIsEcall, 1, e.is_ecall);
    put_bits(words, b + kBShadowSetting, 1, e.shadow_setting);
    put_bits(words, b + kBIsTensorWriter, 1, e.is_tensor_writer);
    put_bits(words, b + kBIsCpasync, 1, e.is_cpasync);
    put_bits(words, b + kBIsCpshape, 1, e.is_cpshape);
    put_bits(words, b + kBIsTmemrd, 1, e.is_tmemrd);
    put_bits(words, b + kBIsLoad, 1, e.is_load);
    put_bits(words, b + kBIsStore, 1, e.is_store);
    put_bits(words, b + kBIsShared, 1, e.is_shared);
}

// ---- entry constructors, one per instruction class the scan distinguishes --

Entry alu(uint32_t rd) {
    Entry e;
    e.unit = Unit::kAlu;
    e.has_rd = rd != 0;
    e.rd = rd;
    return e;
}

Entry alu_srcs(uint32_t rd, uint32_t rs1, uint32_t rs2) {
    Entry e = alu(rd);
    e.has_rd = true;  // an x0 destination still has has_rd for a real ALU op
    e.rs1 = rs1;
    e.rs2 = rs2;
    return e;
}

Entry unit_op(Unit u, uint32_t rd) {
    Entry e;
    e.unit = u;
    e.has_rd = rd != 0;
    e.rd = rd;
    return e;
}

Entry barrier() {
    Entry e;
    e.unit = Unit::kSystem;
    e.is_barrier = true;
    return e;
}

Entry twait(uint32_t threshold) {
    Entry e;
    e.unit = Unit::kSystem;
    e.is_twait = true;
    e.imm = threshold;
    return e;
}

Entry cpwait(uint32_t threshold) {
    Entry e;
    e.unit = Unit::kSystem;
    e.is_cpwait = true;
    e.imm = threshold;
    return e;
}

Entry tmembase(uint32_t base) {
    Entry e;
    e.unit = Unit::kSystem;
    e.is_tmembase = true;
    e.imm = base;
    return e;
}

Entry ebreak() {
    Entry e;
    e.unit = Unit::kSystem;
    e.is_ebreak = true;
    return e;
}

Entry invalid() {
    Entry e;
    e.unit = Unit::kAlu;  // decode's fall-through arm names no real unit
    e.is_invalid = true;
    return e;
}

Entry ecall() {
    Entry e;
    e.unit = Unit::kSystem;
    e.is_ecall = true;
    return e;
}

Entry branch(uint32_t op) {
    Entry e;
    e.unit = Unit::kAlu;
    e.op = op;
    e.shadow_setting = true;
    return e;
}

Entry gload(uint32_t rd) {
    Entry e;
    e.unit = Unit::kLdst;
    e.is_load = true;
    e.has_rd = true;
    e.rd = rd;
    return e;
}

Entry gstore() {
    Entry e;
    e.unit = Unit::kLdst;
    e.is_store = true;
    return e;
}

Entry shld(uint32_t rd) {
    Entry e;
    e.unit = Unit::kLdst;
    e.is_load = true;
    e.is_shared = true;
    e.has_rd = true;
    e.rd = rd;
    return e;
}

Entry shst() {
    Entry e;
    e.unit = Unit::kLdst;
    e.is_store = true;
    e.is_shared = true;
    return e;
}

Entry tmma(uint32_t row_imm) {
    Entry e;
    e.unit = Unit::kTensor;
    e.is_tensor_writer = true;
    e.imm = row_imm;
    return e;
}

Entry cpasync() {
    Entry e;
    e.unit = Unit::kCopy;
    e.is_cpasync = true;
    return e;
}

Entry tmemrd(uint32_t rd, uint32_t row_imm) {
    Entry e;
    e.unit = Unit::kAlu;
    e.is_tmemrd = true;
    e.has_rd = true;
    e.rd = rd;
    e.imm = row_imm;
    return e;
}

// ---- the DUT driver --------------------------------------------------------

class Pair {
public:
    Vws_sb_pair d;

    // Per-warp head face, repacked into the flat port every settle().
    bool hdv[kNumWarps] = {};
    Entry ent[kNumWarps] = {};
    uint32_t mask[kNumWarps] = {};

    Pair() {
        for (int w = 0; w < kNumWarps; w++) mask[w] = 0xFFFFFFFFu;
        zero_inputs();
        reset();
    }

    void zero_inputs() {
        d.hd_valid_q = 0;
        for (int i = 0; i < kEntWords; i++) d.hd_entry_q[i] = 0;
        for (int w = 0; w < kNumWarps; w++) d.mask_q[w] = 0xFFFFFFFFu;
        d.deact_valid_q = 0;
        d.deact_warp_q = 0;
        d.bs_clear = 0;
        d.rdz_clear = 0;
        d.panic_issue_inhibit = 0;
        d.fl_flush = 0;
        d.dv_busy_q = 0;
        d.ten_size_q = 0;
        d.ten_pushes_q = 0;
        d.cp_size_q = 0;
        d.cp_pushes_q = 0;
        d.cp_full_q = 0;
        d.st_fifo_count_q = 0;
        d.st_fifo_pushes_q = 0;
        d.sm_fifo_size_q = 0;
        d.sm_completions_q = 0;
        d.sm_store_path_quiescent_q = 1;
        d.par_conflict = 0;
        d.wb_stall = 0;
        d.cmt_valid_q = 0;
        d.cmt_warp_q = 0;
        d.cmt_dest_q = 0;
        d.tcomp_valid = 0;
        d.tcomp_warp = 0;
        d.ccomp_valid_q = 0;
        d.ccomp_warp_q = 0;
        d.gdec_valid = 0;
        d.gdec_warp = 0;
        d.eret_valid_q = 0;
        d.eret_warp_q = 0;
    }

    void reset() {
        d.rst_n = 0;
        tick();
        tick();
        d.rst_n = 1;
        d.eval();
    }

    void tick() {
        d.clk = 0;
        d.eval();
        d.clk = 1;
        d.eval();
    }

    // Repack the head face and settle the combinational cone. After this the
    // COMBINATIONAL outputs (hd_pop, the scoreboard write faces) reflect this
    // cycle's decision and the REGISTERED outputs still reflect the previous.
    void settle() {
        uint32_t words[kEntWords] = {};
        uint32_t valid = 0;
        for (int w = 0; w < kNumWarps; w++) {
            pack_entry(words, w, ent[w]);
            if (hdv[w]) valid |= (1u << w);
            d.mask_q[w] = mask[w];
        }
        for (int i = 0; i < kEntWords; i++) d.hd_entry_q[i] = words[i];
        d.hd_valid_q = valid;
        d.eval();
    }

    // Take the clock edge; the registered outputs now reflect the settled
    // cycle's decision.
    void advance() {
        tick();
        d.eval();
    }

    void cycle() {
        settle();
        advance();
    }

    void cycles(int n) {
        for (int i = 0; i < n; i++) cycle();
    }

    // Clear the whole head face (nothing is a candidate).
    void no_heads() {
        for (int w = 0; w < kNumWarps; w++) hdv[w] = false;
    }

    void head(int w, const Entry& e) {
        hdv[w] = true;
        ent[w] = e;
    }

    // ---- observation --------------------------------------------------------
    bool issued() const { return d.is_valid_q != 0; }
    uint32_t issued_warp() const {
        return static_cast<uint32_t>((d.is_bundle_q[3] >> 29) & 0x7u);
    }
    uint32_t bundle_bits(int lsb, int width) const {
        uint64_t v = 0;
        for (int i = 0; i < width; i++) {
            const int bit = lsb + i;
            if ((d.is_bundle_q[bit / 32] >> (bit % 32)) & 1u) {
                v |= (uint64_t{1} << i);
            }
        }
        return static_cast<uint32_t>(v);
    }
    uint32_t bundle_mask() const { return bundle_bits(0, 32); }
    uint32_t bundle_imm() const { return bundle_bits(32, 32); }
    uint32_t bundle_rs2() const { return bundle_bits(64, 5); }
    uint32_t bundle_rs1() const { return bundle_bits(69, 5); }
    uint32_t bundle_rd() const { return bundle_bits(74, 5); }
    uint32_t bundle_has_rd() const { return bundle_bits(79, 1); }
    uint32_t bundle_op() const { return bundle_bits(80, 10); }
    uint32_t bundle_unit() const { return bundle_bits(90, 3); }
    uint32_t bundle_pc() const { return bundle_bits(93, 32); }

    uint32_t diag(int w) const {
        return static_cast<uint32_t>((d.diag_q >> (5 * w)) & 0x1Fu);
    }
    uint32_t pending(int w) const { return d.pending_q[w]; }
    uint8_t tensor_cnt(int w) const {
        return static_cast<uint8_t>((d.outstanding_tensor_q >> (8 * w)) & 0xFFu);
    }
    uint8_t copy_cnt(int w) const {
        return static_cast<uint8_t>((d.outstanding_copy_q >> (8 * w)) & 0xFFu);
    }
    uint8_t lsu_cnt(int w) const {
        return static_cast<uint8_t>((d.outstanding_lsu_q >> (8 * w)) & 0xFFu);
    }
};

// Runs one cycle in which exactly warp `w` presents `e` and nothing else does,
// and returns whether it issued.
bool issue_alone(Pair& p, int w, const Entry& e) {
    p.no_heads();
    p.head(w, e);
    p.cycle();
    return p.issued();
}

}  // namespace

// ===========================================================================
// Reset and the empty machine
// ===========================================================================

TEST_CASE("WarpScheduler: reset leaves nothing issued and no state claimed",
          "[rtl][warp_scheduler]") {
    Pair p;
    CHECK(p.issued() == false);
    CHECK(p.d.hd_pop == 0);
    CHECK(p.d.sb_set_en == 0);
    CHECK(p.d.logical_cycle_q == 0);
    for (int w = 0; w < kNumWarps; w++) {
        CHECK(p.pending(w) == 0u);
        CHECK(p.tensor_cnt(w) == 0);
        CHECK(p.lsu_cnt(w) == 0);
    }
}

TEST_CASE("WarpScheduler: an empty buffer diagnoses BUFFER_EMPTY, not INACTIVE",
          "[rtl][warp_scheduler]") {
    // Every warp is resident at reset (§6.2's launch residency is the host
    // interface's; all-active is this stage's stand-in), so an idle machine's
    // warps are ACTIVE with nothing to issue.
    Pair p;
    p.no_heads();
    p.cycle();
    for (int w = 0; w < kNumWarps; w++) CHECK(p.diag(w) == ISO_BUFFER_EMPTY);
    CHECK(p.issued() == false);
    // The logical clock counts every non-frozen cycle whether or not anything
    // issued (§4.3: it is the reserved-SHLD deadline clock, not an issue
    // count).
    CHECK(p.d.logical_cycle_q == 1u);
}

// ===========================================================================
// One issue per cycle, presented at N+1
// ===========================================================================

TEST_CASE("WarpScheduler: a single candidate issues, pops at N and presents at N+1",
          "[rtl][warp_scheduler]") {
    Pair p;
    p.no_heads();
    Entry e = alu_srcs(7, 3, 4);
    e.pc = 0x2000;
    e.op = 0x123;
    p.head(2, e);

    // During the decision cycle the pop pulses and the scoreboard set face is
    // presented; the issue face still carries nothing.
    p.settle();
    CHECK(p.d.hd_pop == (1u << 2));
    CHECK(p.d.sb_set_en == 1);
    CHECK(p.d.sb_set_warp == 2);
    CHECK(p.d.sb_set_reg == 7);
    CHECK(p.issued() == false);

    p.advance();
    // Now the face stands, with every bundle field carried through.
    REQUIRE(p.issued());
    CHECK(p.issued_warp() == 2u);
    CHECK(p.bundle_pc() == 0x2000u);
    CHECK(p.bundle_unit() == static_cast<uint32_t>(Unit::kAlu));
    CHECK(p.bundle_op() == 0x123u);
    CHECK(p.bundle_has_rd() == 1u);
    CHECK(p.bundle_rd() == 7u);
    CHECK(p.bundle_rs1() == 3u);
    CHECK(p.bundle_rs2() == 4u);
    CHECK(p.bundle_mask() == 0xFFFFFFFFu);
    CHECK(p.diag(2) == ISO_ISSUED);
    // §8: the set is visible on the committed plane the cycle after issue.
    CHECK(p.pending(2) == (1u << 7));
}

TEST_CASE("WarpScheduler: exactly one warp issues per cycle",
          "[rtl][warp_scheduler]") {
    Pair p;
    p.no_heads();
    for (int w = 0; w < kNumWarps; w++) p.head(w, alu(0));
    p.settle();
    // A single pop bit — the whole cycle's issue budget.
    uint32_t pops = p.d.hd_pop;
    CHECK(pops != 0u);
    CHECK((pops & (pops - 1)) == 0u);
    p.advance();
    int issued_count = 0;
    for (int w = 0; w < kNumWarps; w++) {
        if (p.diag(w) == ISO_ISSUED) issued_count++;
        else CHECK(p.diag(w) == ISO_READY_NOT_SELECTED);
    }
    CHECK(issued_count == 1);
}

// ===========================================================================
// Loose round robin (§4.3)
// ===========================================================================

TEST_CASE("WarpScheduler: the pointer rotates through all warps, one per cycle",
          "[rtl][warp_scheduler]") {
    Pair p;
    p.no_heads();
    // Every warp offers an x0-destination ALU op: no bitmap slot is reserved
    // (§4.7's x0 rule), so nothing but the pointer decides the order.
    for (int w = 0; w < kNumWarps; w++) p.head(w, alu(0));
    // The pointer starts at 0 and advanced once per cycle since reset; run one
    // cycle to learn where it stands, then check the next 16 are consecutive.
    p.cycle();
    const uint32_t first = p.issued_warp();
    for (int i = 1; i <= 16; i++) {
        p.cycle();
        REQUIRE(p.issued());
        CHECK(p.issued_warp() == ((first + i) % kNumWarps));
    }
}

TEST_CASE("WarpScheduler: the pointer advances on idle and issue-consumed cycles",
          "[rtl][warp_scheduler]") {
    // §4.3: "the RR pointer always advances ... regardless of which warp (if
    // any) actually issued". Two arms: an idle stretch and an issue-consumed
    // stretch must both rotate the scan base by the same amount.
    Pair p;
    p.no_heads();
    for (int w = 0; w < kNumWarps; w++) p.head(w, alu(0));
    p.cycle();
    const uint32_t base = p.issued_warp();

    // Three IDLE cycles.
    p.no_heads();
    p.cycles(3);
    for (int w = 0; w < kNumWarps; w++) p.head(w, alu(0));
    p.cycle();
    CHECK(p.issued_warp() == ((base + 4) % kNumWarps));

    // Three ISSUE-CONSUMED cycles (TMEMBASE: no dispatch output, but it takes
    // the slot and rotates the pointer).
    p.no_heads();
    p.head(0, tmembase(1));
    p.cycles(3);
    for (int w = 0; w < kNumWarps; w++) p.head(w, alu(0));
    p.cycle();
    CHECK(p.issued_warp() == ((base + 8) % kNumWarps));
}

TEST_CASE("WarpScheduler: the scan takes the first eligible warp, not the pointer's",
          "[rtl][warp_scheduler]") {
    // The "loose" half of loose round robin: only warp 5 is ready, so it
    // issues on every cycle no matter where the pointer stands.
    Pair p;
    for (int i = 0; i < kNumWarps + 3; i++) {
        p.no_heads();
        p.head(5, alu(0));
        p.cycle();
        REQUIRE(p.issued());
        CHECK(p.issued_warp() == 5u);
    }
}

// ===========================================================================
// The binding writeback bitmap (§4.3, §4.7)
// ===========================================================================

TEST_CASE("WarpScheduler: an x0 destination reserves no writeback slot and sets no bit",
          "[rtl][warp_scheduler]") {
    // §4.7: an op whose destination is x0 writes nothing, reserves nothing and
    // (§8) marks nothing. Its issue must still happen.
    Pair p;
    Entry e = alu(0);
    e.has_rd = true;  // has_rd with rd == x0 — the case the rule is about
    REQUIRE(issue_alone(p, 1, e));
    CHECK(p.d.sb_set_en == 0);
    CHECK(p.pending(1) == 0u);
}

TEST_CASE("WarpScheduler: MULTIPLY at 13 and ALU at 6 collide on one slot",
          "[rtl][warp_scheduler]") {
    // §4.7's offsets: a MULTIPLY issued at cycle M claims absolute writeback
    // cycle M+13; an ALU issued at cycle A claims A+6. They name the same
    // cycle when A = M+7, and the bitmap must refuse the second.
    Pair p;
    p.no_heads();
    p.head(0, unit_op(Unit::kMultiply, 5));
    p.cycle();
    REQUIRE(p.issued());
    CHECK(p.bundle_unit() == static_cast<uint32_t>(Unit::kMultiply));

    // Six idle cycles, so the ALU decision lands 7 cycles after the multiply's.
    p.no_heads();
    p.cycles(6);

    p.head(1, alu(9));
    p.cycle();
    CHECK(p.issued() == false);
    CHECK(p.diag(1) == ISO_UNIT_BUSY_ALU);

    // One cycle later the ALU aims at the next slot, which is free.
    p.cycle();
    REQUIRE(p.issued());
    CHECK(p.issued_warp() == 1u);
}

TEST_CASE("WarpScheduler: SFU at 26 collides with a later ALU on one slot",
          "[rtl][warp_scheduler]") {
    // SFU offset 26 vs ALU offset 6: the ALU issued 20 cycles later collides.
    Pair p;
    p.no_heads();
    p.head(0, unit_op(Unit::kSfu, 4));
    p.cycle();
    REQUIRE(p.issued());

    p.no_heads();
    p.cycles(19);
    p.head(1, alu(9));
    p.cycle();
    CHECK(p.issued() == false);
    CHECK(p.diag(1) == ISO_UNIT_BUSY_ALU);
    p.cycle();
    CHECK(p.issued());
}

TEST_CASE("WarpScheduler: DIVIDE at 277 collides with a later ALU on one slot",
          "[rtl][warp_scheduler]") {
    // The divide reserves its WORST-CASE slot at issue + 277 (§4.6/§4.7), so
    // an ALU issued 271 cycles later aims at the same absolute cycle. This is
    // the longest-range entry in the bitmap and the reason it is 278 slots
    // long.
    Pair p;
    p.no_heads();
    p.head(0, unit_op(Unit::kDivide, 3));
    p.cycle();
    REQUIRE(p.issued());
    CHECK(p.bundle_unit() == static_cast<uint32_t>(Unit::kDivide));

    // The divide unit reports busy for the whole run so no second divide can
    // be attempted; the ALU is a different unit and is unaffected by it.
    p.d.dv_busy_q = 1;
    p.no_heads();
    p.cycles(270);

    p.head(1, alu(9));
    p.cycle();
    CHECK(p.issued() == false);
    CHECK(p.diag(1) == ISO_UNIT_BUSY_ALU);
    p.cycle();
    REQUIRE(p.issued());
    CHECK(p.issued_warp() == 1u);
}

// ===========================================================================
// Per-unit spacing countdowns (§4.3)
// ===========================================================================

TEST_CASE("WarpScheduler: MULTIPLY issues space by 8 cycles",
          "[rtl][warp_scheduler]") {
    // §4.3: the multiply's lane front end holds one op while the warp drains
    // through ceil(32/4) = 8 groups, so consecutive issues space by 8.
    Pair p;
    p.no_heads();
    p.head(0, unit_op(Unit::kMultiply, 0));
    p.cycle();
    REQUIRE(p.issued());
    for (int i = 1; i < 8; i++) {
        p.cycle();
        INFO("cycle after the first multiply: " << i);
        CHECK(p.issued() == false);
        CHECK(p.diag(0) == ISO_UNIT_BUSY_MULTIPLY);
    }
    p.cycle();
    CHECK(p.issued());
}

TEST_CASE("WarpScheduler: SFU issues space by its 24-cycle occupancy",
          "[rtl][warp_scheduler]") {
    Pair p;
    p.no_heads();
    p.head(0, unit_op(Unit::kSfu, 0));
    p.cycle();
    REQUIRE(p.issued());
    for (int i = 1; i < 24; i++) {
        p.cycle();
        INFO("cycle after the first SFU op: " << i);
        CHECK(p.issued() == false);
        CHECK(p.diag(0) == ISO_UNIT_BUSY_SFU);
    }
    p.cycle();
    CHECK(p.issued());
}

TEST_CASE("WarpScheduler: the ALU has no input-side structural gate",
          "[rtl][warp_scheduler]") {
    // §4.3: the fully-pipelined ALU has iteration latency 0 and is limited
    // only by the writeback bitmap — so a stream of x0 ALU ops issues every
    // single cycle.
    Pair p;
    p.no_heads();
    p.head(0, alu(0));
    for (int i = 0; i < 12; i++) {
        p.cycle();
        INFO("back-to-back ALU cycle " << i);
        CHECK(p.issued());
    }
}

TEST_CASE("WarpScheduler: the LDST addr-gen cadence is 4 and is shared by both paths",
          "[rtl][warp_scheduler]") {
    // §4.3: the address-generation stage holds one op of EITHER path, so a
    // shared-memory op is spaced against a global one by the same countdown.
    Pair p;
    p.no_heads();
    p.head(0, gstore());
    p.cycle();
    REQUIRE(p.issued());
    // Now offer a SHARED store from another warp: it must wait out the same
    // countdown.
    p.no_heads();
    p.head(1, shst());
    for (int i = 1; i < 4; i++) {
        p.cycle();
        INFO("cycle after the global store: " << i);
        CHECK(p.issued() == false);
        CHECK(p.diag(1) == ISO_UNIT_BUSY_LDST);
    }
    p.cycle();
    CHECK(p.issued());
}

TEST_CASE("WarpScheduler: DIVIDE is gated by the travel window, then by busy",
          "[rtl][warp_scheduler]") {
    // §4.3/D6: the gate is `countdown OR busy_q`, with the countdown pinned at
    // exactly 3 — the three registered edges scheduler->opcol->unit during
    // which the unit's busy bit is not yet observable. With busy_q held low
    // (an unrealistic unit, but the point is to isolate the countdown) the
    // second divide is refused for exactly 3 cycles.
    Pair p;
    p.no_heads();
    p.head(0, unit_op(Unit::kDivide, 0));
    p.cycle();
    REQUIRE(p.issued());
    for (int i = 1; i < 3; i++) {
        p.cycle();
        INFO("travel-window cycle " << i);
        CHECK(p.issued() == false);
        CHECK(p.diag(0) == ISO_UNIT_BUSY_DIVIDE);
    }
    p.cycle();
    CHECK(p.issued());

    // With busy_q asserted the gate holds indefinitely past the window.
    p.d.dv_busy_q = 1;
    p.cycles(6);
    CHECK(p.issued() == false);
    CHECK(p.diag(0) == ISO_UNIT_BUSY_DIVIDE);
    p.d.dv_busy_q = 0;
    p.cycle();
    CHECK(p.issued());
}

// ===========================================================================
// Occupancy gates (§4.3), including the wrap of their counters
// ===========================================================================

TEST_CASE("WarpScheduler: the tensor FIFO gate refuses at its cap and reopens",
          "[rtl][warp_scheduler]") {
    // §4.3: future occupancy = committed depth + (issued - pushed), refused
    // when it would overflow tensor_fifo_depth (128 at the default geometry).
    Pair p;
    p.no_heads();
    p.head(0, tmma(0));
    p.d.ten_size_q = 128;  // the FIFO is already full
    p.cycle();
    CHECK(p.issued() == false);
    CHECK(p.diag(0) == ISO_UNIT_BUSY_TENSOR);
    p.d.ten_size_q = 127;  // one slot frees
    p.cycle();
    CHECK(p.issued());
    // ... and the op just issued counts against the gate immediately, so the
    // next one is refused until the FIFO's push counter catches up.
    p.cycle();
    CHECK(p.issued() == false);
    CHECK(p.diag(0) == ISO_UNIT_BUSY_TENSOR);
}

TEST_CASE("WarpScheduler: the copy FIFO gate honors the engine's own full flag",
          "[rtl][warp_scheduler]") {
    Pair p;
    p.no_heads();
    p.head(0, cpasync());
    p.d.cp_full_q = 1;
    p.cycle();
    CHECK(p.issued() == false);
    CHECK(p.diag(0) == ISO_UNIT_BUSY_COPY);
    p.d.cp_full_q = 0;
    p.cycle();
    CHECK(p.issued());
    CHECK(p.copy_cnt(0) == 1);
}

TEST_CASE("WarpScheduler: the global LDST occupancy gate survives its counters' wrap",
          "[rtl][warp_scheduler]") {
    // Both totals are free-running WRAPPING counters and only their modular
    // difference is meaningful (§4.3). Drive a long stream of global stores
    // with the FIFO's push counter following one cycle behind, so both
    // counters wrap several times; the gate must stay open throughout.
    Pair p;
    p.no_heads();
    p.head(0, gstore());
    uint32_t pushes = 0;
    int issues = 0;
    // 4-cycle addr-gen cadence x 64 issues = well past the 4-bit counters'
    // wrap (16).
    for (int c = 0; c < 4 * 64; c++) {
        p.settle();
        const bool will_issue = (p.d.hd_pop != 0);
        p.advance();
        if (will_issue) {
            issues++;
            // The FIFO pushes and retires the entry immediately behind us:
            // the push counter advances and the entry retires, so the warp's
            // gather budget frees too.
            pushes = (pushes + 1) & 0xFu;
            p.d.st_fifo_pushes_q = pushes;
            p.d.eret_valid_q = 1;
            p.d.eret_warp_q = 0;
        } else {
            p.d.eret_valid_q = 0;
        }
    }
    p.d.eret_valid_q = 0;
    // 64 issues at a 4-cycle cadence over 256 cycles: the cadence, not the
    // occupancy gate, is what bounds the stream.
    CHECK(issues == 64);
}

TEST_CASE("WarpScheduler: the per-warp gather budget refuses a warp's fifth global op",
          "[rtl][warp_scheduler]") {
    // §4.3/§5.2.1: a global op is ineligible while its warp already has
    // gather_entries (4) entries outstanding. Distinct from a busy unit —
    // it carries its own diagnostic.
    Pair p;
    p.no_heads();
    p.head(0, gload(5));
    // Four issues at the 4-cycle addr-gen cadence. The addr-gen FIFO swallows
    // each entry immediately (its push counter follows) so the FIFO-occupancy
    // gate stays open and the WARP's own budget is the only thing left to
    // refuse; the arbiter clears each pending bit straight away so the WAW
    // gate does not fire first either.
    uint32_t pushes = 0;
    for (int i = 0; i < 4; i++) {
        p.cycle();
        REQUIRE(p.issued());
        pushes++;
        p.d.st_fifo_pushes_q = pushes;
        p.d.cmt_valid_q = 1;
        p.d.cmt_warp_q = 0;
        p.d.cmt_dest_q = 5;
        p.cycles(3);
        p.d.cmt_valid_q = 0;
    }
    CHECK(p.lsu_cnt(0) == 4);
    p.cycles(4);
    CHECK(p.issued() == false);
    CHECK(p.diag(0) == ISO_LSU_OUTSTANDING);

    // One entry retires: the warp becomes eligible the cycle after (§8's
    // registered decrement).
    p.d.eret_valid_q = 1;
    p.d.eret_warp_q = 0;
    p.cycle();
    p.d.eret_valid_q = 0;
    CHECK(p.lsu_cnt(0) == 3);
    p.cycle();
    CHECK(p.issued());
}

// ===========================================================================
// Scoreboard gates (§4.3, §8)
// ===========================================================================

TEST_CASE("WarpScheduler: RAW on rs1 and rs2, WAW on rd",
          "[rtl][warp_scheduler]") {
    Pair p;
    // Claim x9 by issuing a writer, then offer readers of it.
    REQUIRE(issue_alone(p, 0, alu(9)));
    CHECK(p.pending(0) == (1u << 9));

    // RAW via rs1.
    p.no_heads();
    p.head(0, alu_srcs(0, 9, 0));
    p.cycle();
    CHECK(p.issued() == false);
    CHECK(p.diag(0) == ISO_SCOREBOARD);

    // RAW via rs2.
    p.no_heads();
    p.head(0, alu_srcs(0, 0, 9));
    p.cycle();
    CHECK(p.issued() == false);
    CHECK(p.diag(0) == ISO_SCOREBOARD);

    // WAW via rd.
    p.no_heads();
    p.head(0, alu(9));
    p.cycle();
    CHECK(p.issued() == false);
    CHECK(p.diag(0) == ISO_SCOREBOARD);

    // The arbiter commits the write; §8 makes the clear visible next cycle and
    // the warp eligible on the scan after that.
    p.d.cmt_valid_q = 1;
    p.d.cmt_warp_q = 0;
    p.d.cmt_dest_q = 9;
    p.cycle();
    p.d.cmt_valid_q = 0;
    CHECK(p.pending(0) == 0u);
    p.cycle();
    CHECK(p.issued());
}

TEST_CASE("WarpScheduler: one warp's pending bits do not gate another warp",
          "[rtl][warp_scheduler]") {
    Pair p;
    REQUIRE(issue_alone(p, 0, alu(9)));
    p.no_heads();
    p.head(1, alu_srcs(0, 9, 9));
    p.cycle();
    CHECK(p.issued());
    CHECK(p.issued_warp() == 1u);
}

TEST_CASE("WarpScheduler: a source field reading x0 never blocks",
          "[rtl][warp_scheduler]") {
    // Bit 0 of every warp's pending word is a constant zero (§7/§8), which is
    // what lets the scan read both source fields unconditionally.
    Pair p;
    p.no_heads();
    p.head(3, alu_srcs(0, 0, 0));
    p.cycle();
    CHECK(p.issued());
}

// ===========================================================================
// TWAIT / CPWAIT counter holds (§2.5, §2.7.3)
// ===========================================================================

TEST_CASE("WarpScheduler: TWAIT holds while the counter exceeds its threshold",
          "[rtl][warp_scheduler]") {
    Pair p;
    // Three tensor writers raise warp 0's counter to 3. They are off-arbiter
    // and reserve nothing, so they issue back to back.
    p.no_heads();
    p.head(0, tmma(0));
    p.cycles(3);
    CHECK(p.tensor_cnt(0) == 3);

    // wait_group(1): held while the counter is > 1.
    p.no_heads();
    p.head(0, twait(1));
    p.cycle();
    CHECK(p.issued() == false);
    CHECK(p.diag(0) == ISO_AT_TWAIT);

    // One completion: counter 2, still held.
    p.d.tcomp_valid = 1;
    p.d.tcomp_warp = 0;
    p.cycle();
    p.d.tcomp_valid = 0;
    CHECK(p.tensor_cnt(0) == 2);
    p.cycle();
    CHECK(p.issued() == false);
    CHECK(p.diag(0) == ISO_AT_TWAIT);

    // A second completion takes it to 1 == the threshold, which releases.
    p.d.tcomp_valid = 1;
    p.cycle();
    p.d.tcomp_valid = 0;
    CHECK(p.tensor_cnt(0) == 1);
    p.cycle();
    CHECK(p.issued() == false);   // TWAIT is ISSUE-CONSUMED: no dispatch face
    CHECK(p.diag(0) == ISO_ISSUED);
}

TEST_CASE("WarpScheduler: TWAIT imm=0 is the full drain",
          "[rtl][warp_scheduler]") {
    Pair p;
    p.no_heads();
    p.head(0, tmma(0));
    p.cycle();
    CHECK(p.tensor_cnt(0) == 1);
    p.no_heads();
    p.head(0, twait(0));
    p.cycle();
    CHECK(p.diag(0) == ISO_AT_TWAIT);
    p.d.tcomp_valid = 1;
    p.d.tcomp_warp = 0;
    p.cycle();
    p.d.tcomp_valid = 0;
    CHECK(p.tensor_cnt(0) == 0);
    p.cycle();
    CHECK(p.diag(0) == ISO_ISSUED);
}

TEST_CASE("WarpScheduler: CPWAIT is TWAIT's twin on the copy counter",
          "[rtl][warp_scheduler]") {
    Pair p;
    p.no_heads();
    p.head(0, cpasync());
    p.cycles(2);
    CHECK(p.copy_cnt(0) == 2);

    p.no_heads();
    p.head(0, cpwait(0));
    p.cycle();
    CHECK(p.diag(0) == ISO_AT_CPWAIT);
    // The engine's completion pulse is REGISTERED; two of them drain it.
    for (int i = 0; i < 2; i++) {
        p.d.ccomp_valid_q = 1;
        p.d.ccomp_warp_q = 0;
        p.cycle();
        p.d.ccomp_valid_q = 0;
    }
    CHECK(p.copy_cnt(0) == 0);
    p.cycle();
    CHECK(p.diag(0) == ISO_ISSUED);
    CHECK(p.issued() == false);  // issue-consumed
}

// ===========================================================================
// The branch shadow (§4.3)
// ===========================================================================

TEST_CASE("WarpScheduler: every shadow-setting class parks its warp until a clear",
          "[rtl][warp_scheduler]") {
    // §4.3/row 5: BRANCH, JAL, JALR and JOIN all enter the shadow (SETRPC does
    // not). Decode hands the scheduler one pre-decoded bit for the four, so the
    // four are driven with their distinct ALU op classes to keep the arm
    // honest about which field it reads.
    const uint32_t op_branch = (1u << 8);              // ALU_CLS_BRANCH
    const uint32_t op_jal = (2u << 8) | (1u << 7);     // ALU_CLS_JUMP, taken
    const uint32_t op_jalr = (2u << 8) | (1u << 4);    // ALU_CLS_JUMP, JALR
    const uint32_t op_join = (3u << 8) | (1u << 4);    // ALU_CLS_SPECIAL, JOIN
    const uint32_t ops[4] = {op_branch, op_jal, op_jalr, op_join};

    for (int k = 0; k < 4; k++) {
        Pair p;
        p.no_heads();
        p.head(4, branch(ops[k]));
        p.cycle();
        REQUIRE(p.issued());
        CHECK(p.bundle_op() == ops[k]);

        // The warp is ineligible from the next scan on, whatever it offers.
        p.no_heads();
        p.head(4, alu(0));
        p.cycle();
        CHECK(p.issued() == false);
        CHECK(p.diag(4) == ISO_BRANCH_SHADOW);
    }
}

TEST_CASE("WarpScheduler: the ALU's correct-resolve clears the shadow",
          "[rtl][warp_scheduler]") {
    Pair p;
    p.no_heads();
    p.head(4, branch(1u << 8));
    p.cycle();
    p.no_heads();
    p.head(4, alu(0));
    p.cycle();
    CHECK(p.diag(4) == ISO_BRANCH_SHADOW);

    p.d.bs_clear = (1u << 4);
    p.cycle();
    p.d.bs_clear = 0;
    // The clear is registered, so the warp is eligible on the NEXT scan.
    p.cycle();
    CHECK(p.issued());
    CHECK(p.issued_warp() == 4u);
}

TEST_CASE("WarpScheduler: fetch's redirect-applied clears the shadow",
          "[rtl][warp_scheduler]") {
    // §4.3: on a misprediction the clear is deferred to the cycle fetch
    // applies the redirect, so the scheduler keeps seeing the shadow until
    // then. The two clear paths are peers here.
    Pair p;
    p.no_heads();
    p.head(2, branch(1u << 8));
    p.cycle();
    p.no_heads();
    p.head(2, alu(0));
    p.cycle();
    CHECK(p.diag(2) == ISO_BRANCH_SHADOW);
    p.d.rdz_clear = (1u << 2);
    p.cycle();
    p.d.rdz_clear = 0;
    p.cycle();
    CHECK(p.issued());
    CHECK(p.issued_warp() == 2u);
}

// ===========================================================================
// The barrier (§4.9, §5.7)
// ===========================================================================

TEST_CASE("WarpScheduler: arrivals park their warps and the last one releases all",
          "[rtl][warp_scheduler]") {
    Pair p;
    // Each warp issues its BARRIER on its own cycle (one issue per cycle) and
    // parks. Barriers are issue-consumed: no dispatch face, and the arriving
    // warp's own diagnostic is AT_BARRIER.
    for (int i = 0; i < kNumWarps; i++) {
        p.no_heads();
        for (int w = 0; w < kNumWarps; w++) p.head(w, barrier());
        p.cycle();
        CHECK(p.issued() == false);
    }
    // Every warp has arrived, so the release broadcast fires and the warps are
    // candidates again; each now offers an ordinary ALU op.
    p.no_heads();
    for (int w = 0; w < kNumWarps; w++) p.head(w, alu(0));
    p.cycle();
    CHECK(p.issued());
}

TEST_CASE("WarpScheduler: a parked warp cannot issue past its barrier",
          "[rtl][warp_scheduler]") {
    Pair p;
    p.no_heads();
    p.head(0, barrier());
    p.cycle();
    CHECK(p.diag(0) == ISO_AT_BARRIER);
    // Warp 0 now offers post-barrier work; it must stay parked while the other
    // seven warps have not arrived.
    p.no_heads();
    p.head(0, alu(0));
    for (int i = 0; i < 6; i++) {
        p.cycle();
        CHECK(p.issued() == false);
        CHECK(p.diag(0) == ISO_AT_BARRIER);
    }
}

TEST_CASE("WarpScheduler: the release waits for the scratchpad store path to drain",
          "[rtl][warp_scheduler]") {
    // §5.7's RTL note: the release must not outrun an arrived warp's SHSTs
    // draining toward the banks. The arrived bitmask alone does not provide
    // it, so the release ANDs the unit's quiescence.
    Pair p;
    p.d.sm_store_path_quiescent_q = 0;
    for (int i = 0; i < kNumWarps; i++) {
        p.no_heads();
        for (int w = 0; w < kNumWarps; w++) p.head(w, barrier());
        p.cycle();
    }
    // All eight have arrived, but the store path is busy: no release.
    p.no_heads();
    for (int w = 0; w < kNumWarps; w++) p.head(w, alu(0));
    p.cycles(4);
    CHECK(p.issued() == false);
    for (int w = 0; w < kNumWarps; w++) CHECK(p.diag(w) == ISO_AT_BARRIER);

    // The path drains; the release fires on that cycle's scan.
    p.d.sm_store_path_quiescent_q = 1;
    p.cycle();
    CHECK(p.issued());
}

TEST_CASE("WarpScheduler: a retired warp drops out of the release count",
          "[rtl][warp_scheduler]") {
    // §4.9: the release target is the RESIDENT warp count, so a barrier
    // reached only by the still-resident warps still releases.
    Pair p;
    // Seven warps arrive; warp 7 never will.
    for (int i = 0; i < 7; i++) {
        p.no_heads();
        for (int w = 0; w < 7; w++) p.head(w, barrier());
        p.cycle();
    }
    p.no_heads();
    for (int w = 0; w < 7; w++) p.head(w, alu(0));
    p.cycles(3);
    CHECK(p.issued() == false);

    // Warp 7 retires (ECALL's deactivation returns on the deact face). The
    // next scan's release counts seven resident, seven arrived.
    p.d.deact_valid_q = 1;
    p.d.deact_warp_q = 7;
    p.cycle();
    p.d.deact_valid_q = 0;
    p.cycle();
    CHECK(p.issued());
}

TEST_CASE("WarpScheduler: a deactivated warp is excluded from eligibility",
          "[rtl][warp_scheduler]") {
    Pair p;
    p.d.deact_valid_q = 1;
    p.d.deact_warp_q = 3;
    p.cycle();
    p.d.deact_valid_q = 0;
    p.no_heads();
    p.head(3, alu(0));
    p.cycle();
    CHECK(p.issued() == false);
    CHECK(p.diag(3) == ISO_INACTIVE);
}

// ===========================================================================
// The writeback-stall freeze (§4.3, §4.7, §4.9) — the two interactions no
// simulator test covers
// ===========================================================================

TEST_CASE("WarpScheduler: a stalled cycle freezes issue and holds the face",
          "[rtl][warp_scheduler]") {
    Pair p;
    p.no_heads();
    p.head(0, alu(6));
    p.cycle();
    REQUIRE(p.issued());
    const uint32_t held_pc = p.bundle_pc();

    // A stall arrives with another candidate standing. Nothing pops, nothing
    // is claimed, and the face holds the instruction already presented —
    // clearing it would lose the issue, which is why the stall is global.
    p.no_heads();
    p.head(1, alu(7));
    p.d.wb_stall = 1;
    for (int i = 0; i < 3; i++) {
        p.settle();
        CHECK(p.d.hd_pop == 0u);
        CHECK(p.d.sb_set_en == 0);
        p.advance();
        CHECK(p.issued());
        CHECK(p.bundle_pc() == held_pc);
        CHECK(p.bundle_rd() == 6u);
    }
    // The logical clock is frozen too (it counts NON-frozen cycles only).
    const uint32_t lc_frozen = p.d.logical_cycle_q;
    p.settle();
    p.advance();
    CHECK(p.d.logical_cycle_q == lc_frozen);

    // The stall clears and the held cycle re-evaluates identically.
    p.d.wb_stall = 0;
    p.cycle();
    REQUIRE(p.issued());
    CHECK(p.issued_warp() == 1u);
    CHECK(p.d.logical_cycle_q == lc_frozen + 1);
}

TEST_CASE("WarpScheduler: a stall freezes barrier arrival, park and release",
          "[rtl][warp_scheduler]") {
    // §4.9's last bullet: the arrival, park and release logic ride the same
    // gated commit as the rest of the issue stage.
    Pair p;
    // (a) ARRIVAL is frozen: a BARRIER presented under a stall does not park
    //     its warp.
    p.no_heads();
    p.head(0, barrier());
    p.d.wb_stall = 1;
    p.cycles(3);
    CHECK(p.d.hd_pop == 0u);
    p.d.wb_stall = 0;
    p.cycle();
    CHECK(p.diag(0) == ISO_AT_BARRIER);  // it parks now, not during the stall

    // (b) PARK survives a stall: warp 0 offers post-barrier work under a
    //     stall and after it, and stays parked either way.
    p.no_heads();
    p.head(0, alu(0));
    p.d.wb_stall = 1;
    p.cycles(2);
    p.d.wb_stall = 0;
    p.cycle();
    CHECK(p.issued() == false);
    CHECK(p.diag(0) == ISO_AT_BARRIER);

    // (c) RELEASE is frozen: bring the other seven in, then stall. Nothing
    //     releases until the stall clears.
    for (int i = 0; i < 7; i++) {
        p.no_heads();
        for (int w = 1; w < kNumWarps; w++) p.head(w, barrier());
        p.cycle();
    }
    p.no_heads();
    for (int w = 0; w < kNumWarps; w++) p.head(w, alu(0));
    p.d.wb_stall = 1;
    p.cycles(3);
    CHECK(p.issued() == false);
    for (int w = 0; w < kNumWarps; w++) CHECK(p.diag(w) == ISO_AT_BARRIER);
    p.d.wb_stall = 0;
    p.cycle();
    CHECK(p.issued());
}

TEST_CASE("WarpScheduler: counter decrements land on stalled cycles and release their gates",
          "[rtl][warp_scheduler]") {
    // §8: the scoreboard commits UN-GATED — it has no stall pin at all — so a
    // completion pulse presented during a stalled cycle is consumed exactly
    // once, on that cycle. The increments cannot collide with it because
    // increments happen at issue and issue is what the stall freezes.
    Pair p;
    // Build up all three counters: 2 tensor, 2 copy, 2 LSU entries.
    p.no_heads();
    p.head(0, tmma(0));
    p.cycles(2);
    p.no_heads();
    p.head(0, cpasync());
    p.cycles(2);
    p.no_heads();
    p.head(0, gstore());
    p.cycle();
    p.cycles(4);
    CHECK(p.tensor_cnt(0) == 2);
    CHECK(p.copy_cnt(0) == 2);
    CHECK(p.lsu_cnt(0) == 2);

    // Now stall, and drive every completion family during the stall.
    p.no_heads();
    p.d.wb_stall = 1;

    p.d.tcomp_valid = 1;
    p.d.tcomp_warp = 0;
    p.d.ccomp_valid_q = 1;
    p.d.ccomp_warp_q = 0;
    p.d.gdec_valid = 1;
    p.d.gdec_warp = 0;
    p.d.eret_valid_q = 1;
    p.d.eret_warp_q = 0;
    p.cycle();
    p.d.tcomp_valid = 0;
    p.d.ccomp_valid_q = 0;
    p.d.gdec_valid = 0;
    p.d.eret_valid_q = 0;
    // One tensor, one copy, and BOTH LSU edges landed on the stalled cycle.
    CHECK(p.tensor_cnt(0) == 1);
    CHECK(p.copy_cnt(0) == 1);
    CHECK(p.lsu_cnt(0) == 0);

    p.d.tcomp_valid = 1;
    p.d.ccomp_valid_q = 1;
    p.cycle();
    p.d.tcomp_valid = 0;
    p.d.ccomp_valid_q = 0;
    CHECK(p.tensor_cnt(0) == 0);
    CHECK(p.copy_cnt(0) == 0);

    // The gates the counters drive release on the first non-stalled scan.
    const uint32_t diag_before = p.diag(0);
    p.no_heads();
    p.head(0, twait(0));
    p.cycles(2);
    // Still stalled: the scan never ran, so the plane holds its pre-stall
    // value rather than diagnosing the TWAIT at all.
    CHECK(p.diag(0) == diag_before);
    p.d.wb_stall = 0;
    p.cycle();
    CHECK(p.diag(0) == ISO_ISSUED);

    p.no_heads();
    p.head(0, cpwait(0));
    p.cycle();
    CHECK(p.diag(0) == ISO_ISSUED);
}

// ===========================================================================
// §8's set rule and its one suppression
// ===========================================================================

TEST_CASE("WarpScheduler: a fully inactive global load sets no pending bit but still counts",
          "[rtl][warp_scheduler]") {
    // §8: such a load's only completion is the coalescer's entry-retire, which
    // carries no destination — a bit set for it would never clear. The
    // outstanding-LSU count is deliberately NOT suppressed: the op really
    // occupies a coalescer entry, and entry-retire really releases it.
    Pair p;
    p.no_heads();
    p.mask[0] = 0;
    p.head(0, gload(11));
    p.settle();
    CHECK(p.d.sb_set_en == 0);
    CHECK(p.d.linc_en == 1);
    CHECK(p.d.linc_warp == 0);
    p.advance();
    REQUIRE(p.issued());
    CHECK(p.bundle_mask() == 0u);
    CHECK(p.pending(0) == 0u);
    CHECK(p.lsu_cnt(0) == 1);
}

TEST_CASE("WarpScheduler: the suppression is scoped to the global path only",
          "[rtl][warp_scheduler]") {
    // §8 is explicit that the exception is not generalized: every other unit's
    // writeback presents regardless of the mask, so its set and its clear stay
    // paired. A zero-mask ALU op therefore DOES claim its bit.
    Pair p;
    p.no_heads();
    p.mask[1] = 0;
    p.head(1, alu(12));
    p.settle();
    CHECK(p.d.sb_set_en == 1);
    p.advance();
    CHECK(p.pending(1) == (1u << 12));

    // ... and so does a zero-mask SHARED load, which is not on the global path.
    Pair q;
    q.no_heads();
    q.mask[2] = 0;
    q.head(2, shld(13));
    q.settle();
    CHECK(q.d.sb_set_en == 1);
    q.advance();
    CHECK(q.pending(2) == (1u << 13));
}

TEST_CASE("WarpScheduler: a shared op never counts against the LSU budget",
          "[rtl][warp_scheduler]") {
    // §8: shared-memory ops take the scratchpad FIFO and reach neither the
    // coalescing unit nor the gather file, so they never touch the counter.
    Pair p;
    p.no_heads();
    p.head(0, shst());
    p.settle();
    CHECK(p.d.linc_en == 0);
    p.advance();
    CHECK(p.lsu_cnt(0) == 0);
}

// ===========================================================================
// Per-warp side state (§2.5, §2.7.1) and the sidebands
// ===========================================================================

TEST_CASE("WarpScheduler: TMEMBASE latches per warp and the row wraps to 12 bits",
          "[rtl][warp_scheduler]") {
    // §2.2/§2.5: after TMEMBASE b, a TMEM row reference resolves to
    // (b + row_imm) & 0xFFF — wrapped ONCE.
    Pair p;
    p.no_heads();
    p.head(0, tmembase(0x100));
    p.cycle();
    CHECK(p.issued() == false);   // issue-consumed
    CHECK(p.diag(0) == ISO_ISSUED);

    p.no_heads();
    p.head(0, tmma(0x002));
    p.cycle();
    REQUIRE(p.issued());
    CHECK(p.d.tmrow_q == 0x102u);
    CHECK(p.tensor_cnt(0) == 1);

    // The base is per warp: warp 1 never wrote one.
    p.no_heads();
    p.head(1, tmma(0x005));
    p.cycle();
    REQUIRE(p.issued());
    CHECK(p.d.tmrow_q == 0x005u);

    // And the sum wraps at 12 bits rather than carrying out.
    p.no_heads();
    p.head(2, tmembase(0xFFF));
    p.cycle();
    p.no_heads();
    p.head(2, tmma(0x003));
    p.cycle();
    REQUIRE(p.issued());
    CHECK(p.d.tmrow_q == 0x002u);
}

TEST_CASE("WarpScheduler: CPASYNC takes the copy counter and the FIFO slot, and nothing else",
          "[rtl][warp_scheduler]") {
    // THE COPY SHAPE IS DISPATCH-SIDE STATE (§2.7.1). CPSHAPE writes
    // {S, R, L, mode} from two GPR operand VALUES and CPASYNC snapshots them,
    // so both effects live where operand values exist — beside the copy
    // dispatch path, not at issue. The single-slot in-order operand collector
    // is what makes the program order exact there. What the ISSUE stage owes
    // a CPASYNC is therefore only what it can see: the outstanding-copy
    // increment (§8) and the copy-FIFO occupancy gate (§4.3). This arm pins
    // that boundary — the descriptor dispatches through the bundle, the
    // counter takes it, and no shape sideband is claimed at issue.
    Pair p;
    p.no_heads();
    p.head(0, cpasync());
    p.settle();
    CHECK(p.d.cinc_en == 1);
    CHECK(p.d.sb_set_en == 0);      // CPASYNC has no rd (§4.7)
    CHECK(p.d.linc_en == 0);        // and touches neither memory structure
    p.advance();
    REQUIRE(p.issued());
    CHECK(p.bundle_unit() == static_cast<uint32_t>(Unit::kCopy));
    CHECK(p.copy_cnt(0) == 1);

    // Per warp: a second warp's descriptor charges its own counter only.
    p.no_heads();
    p.head(1, cpasync());
    p.cycle();
    REQUIRE(p.issued());
    CHECK(p.copy_cnt(0) == 1);
    CHECK(p.copy_cnt(1) == 1);
}

// ===========================================================================
// The TMEMRD row-parity port gate (§4.3, §7.1)
// ===========================================================================

TEST_CASE("WarpScheduler: TMEMRD defers on a row-parity conflict and issues otherwise",
          "[rtl][warp_scheduler]") {
    // The orchestrator publishes the parity its drain will read two cycles
    // out; a TMEMRD whose own resolved row parity matches is ineligible for
    // that cycle only.
    Pair p;
    p.no_heads();
    p.head(0, tmemrd(6, 0x004));   // an EVEN row
    p.d.par_conflict = 0x1;        // the even slice is claimed
    p.cycle();
    CHECK(p.issued() == false);
    CHECK(p.diag(0) == ISO_TMEM_PORT_PARITY);

    // The odd slice being claimed does not touch an even row.
    p.d.par_conflict = 0x2;
    p.cycle();
    CHECK(p.issued());

    // ... and the mirror image for an odd row.
    p.no_heads();
    p.head(1, tmemrd(6, 0x005));
    p.d.par_conflict = 0x2;
    p.cycle();
    CHECK(p.issued() == false);
    CHECK(p.diag(1) == ISO_TMEM_PORT_PARITY);
    p.d.par_conflict = 0x1;
    p.cycle();
    CHECK(p.issued());
}

TEST_CASE("WarpScheduler: TMEMRD's parity follows the per-warp TMEM base",
          "[rtl][warp_scheduler]") {
    // The resolved row is (base + imm) & 0xFFF, so an odd base flips the
    // parity of an even immediate.
    Pair p;
    p.no_heads();
    p.head(0, tmembase(1));
    p.cycle();
    p.no_heads();
    // An x0 destination: the read claims no pending bit (§4.7/§8), so the WAW
    // gate cannot fire ahead of the parity gate on the repeat below.
    p.head(0, tmemrd(0, 0x004));   // row 5 — ODD
    p.d.par_conflict = 0x1;        // even claimed: no conflict
    p.cycle();
    CHECK(p.issued());
    p.d.par_conflict = 0x2;        // odd claimed: conflict
    p.cycle();
    CHECK(p.issued() == false);
    CHECK(p.diag(0) == ISO_TMEM_PORT_PARITY);
}

// ===========================================================================
// The SHLD reserved-writeback gate (§4.3, §4.7)
// ===========================================================================

TEST_CASE("WarpScheduler: a shared load on an empty path reserves its slot and stamps a deadline",
          "[rtl][warp_scheduler]") {
    // §4.3: with the shared path empty the fast-path distance holds, so the
    // load claims the bitmap slot at issue + 12 (the fast-path distance plus
    // the one-cycle hold margin) and is stamped with the matching deadline in
    // the scheduler's logical-cycle clock.
    Pair p;
    p.no_heads();
    p.head(0, shld(8));
    p.settle();
    const uint32_t lc_before = p.d.logical_cycle_q;
    p.advance();
    REQUIRE(p.issued());
    REQUIRE(p.d.swb_valid_q);
    // The clock advances on this cycle, so the deadline is (lc_before + 1) + 12.
    CHECK(p.d.logical_cycle_q == lc_before + 1);
    CHECK(p.d.swb_deadline_q == lc_before + 1 + 12);
}

TEST_CASE("WarpScheduler: a store on the shared path takes no reservation",
          "[rtl][warp_scheduler]") {
    Pair p;
    p.no_heads();
    p.head(0, shst());
    p.cycle();
    REQUIRE(p.issued());
    CHECK(p.d.swb_valid_q == 0);
}

TEST_CASE("WarpScheduler: a reservable shared load whose slot is claimed is DEFERRED",
          "[rtl][warp_scheduler]") {
    // §4.3: a deferral costs one warp one issue slot; issuing unreserved onto
    // a claimed slot would freeze the whole machine for a cycle. The collision
    // is arranged with a MULTIPLY (offset 13) issued one cycle before the
    // shared load (offset 12), which is the pair that names the same absolute
    // writeback cycle.
    Pair p;
    p.no_heads();
    p.head(0, unit_op(Unit::kMultiply, 5));
    p.cycle();
    REQUIRE(p.issued());

    p.no_heads();
    p.head(1, shld(8));
    p.cycle();
    CHECK(p.issued() == false);
    CHECK(p.diag(1) == ISO_UNIT_BUSY_LDST);
    CHECK(p.d.swb_valid_q == 0);

    // One cycle later it aims at the next slot, which is free.
    p.cycle();
    REQUIRE(p.issued());
    CHECK(p.d.swb_valid_q == 1);
}

TEST_CASE("WarpScheduler: an occupied unpredictable shared path issues unreserved",
          "[rtl][warp_scheduler]") {
    // A shared STORE in flight makes the path's timing unpredictable
    // (§4.3's predictor invalidation), so the next shared load issues WITHOUT
    // a reservation rather than being deferred.
    Pair p;
    p.no_heads();
    p.head(0, shst());
    p.cycle();
    REQUIRE(p.issued());
    // The store is in flight: issued 1, completions 0.
    p.no_heads();
    p.head(1, shld(8));
    p.cycles(4);   // wait out the addr-gen cadence
    REQUIRE(p.issued());
    CHECK(p.d.swb_valid_q == 0);
}

// ===========================================================================
// The fault arms (§4.8.1, §4.8.3) and the panic inhibit
// ===========================================================================

TEST_CASE("WarpScheduler: EBREAK registers a fault at issue and dispatches nothing",
          "[rtl][warp_scheduler]") {
    Pair p;
    p.no_heads();
    p.head(5, ebreak());
    p.cycle();
    CHECK(p.issued() == false);       // issue-consumed
    REQUIRE(p.d.pf_valid_q);
    CHECK(p.d.pf_warp_q == 5);
    CHECK(p.d.pf_cause_q == 0x0);     // the r31 cause is the controller's read
    CHECK(p.diag(5) == ISO_ISSUED);
    // The registration is a one-cycle pulse.
    p.no_heads();
    p.cycle();
    CHECK(p.d.pf_valid_q == 0);
}

TEST_CASE("WarpScheduler: an INVALID decode registers cause 0x2",
          "[rtl][warp_scheduler]") {
    Pair p;
    p.no_heads();
    p.head(2, invalid());
    p.cycle();
    CHECK(p.issued() == false);
    REQUIRE(p.d.pf_valid_q);
    CHECK(p.d.pf_warp_q == 2);
    CHECK(p.d.pf_cause_q == 0x2);
}

TEST_CASE("WarpScheduler: the panic inhibit closes the boundary-cycle commit window",
          "[rtl][warp_scheduler]") {
    // §4.8.1 step 2: no further instruction issues after the registration
    // cycle. The inhibit is a top-of-cycle combinational input; the flush the
    // controller drives on the same cycle is what discards the held face.
    Pair p;
    p.no_heads();
    p.head(5, ebreak());
    p.cycle();
    REQUIRE(p.d.pf_valid_q);

    // Another warp is ready, but the inhibit refuses the cycle entirely.
    p.no_heads();
    p.head(1, alu(4));
    p.d.panic_issue_inhibit = 1;
    p.settle();
    CHECK(p.d.hd_pop == 0u);
    CHECK(p.d.sb_set_en == 0);
    p.advance();
    CHECK(p.issued() == false);
    CHECK(p.pending(1) == 0u);

    // The flush clears the scheduling state; the fault face goes with it.
    p.d.fl_flush = 1;
    p.cycle();
    p.d.fl_flush = 0;
    CHECK(p.d.pf_valid_q == 0);
    CHECK(p.d.logical_cycle_q == 0u);
}

TEST_CASE("WarpScheduler: the flush clears the shadow and the barrier state",
          "[rtl][warp_scheduler]") {
    // §4.8.1 step 3: the cascade discards every speculatively-fetched
    // wrong-path instruction and resets the branch-shadow state.
    Pair p;
    p.no_heads();
    p.head(0, branch(1u << 8));
    p.cycle();
    p.no_heads();
    p.head(1, barrier());
    p.cycle();
    CHECK(p.diag(1) == ISO_AT_BARRIER);

    p.d.fl_flush = 1;
    p.cycle();
    p.d.fl_flush = 0;

    // Both warps are ordinary candidates again.
    p.no_heads();
    p.head(0, alu(0));
    p.cycle();
    CHECK(p.issued());
    p.no_heads();
    p.head(1, alu(0));
    p.cycle();
    CHECK(p.issued());
    CHECK(p.issued_warp() == 1u);
}

// ===========================================================================
// Diagnostics
// ===========================================================================

TEST_CASE("WarpScheduler: the diagnostics plane names each warp's own blocking gate",
          "[rtl][warp_scheduler]") {
    // One cycle, six warps blocked for six different reasons, one issuing —
    // the plane must attribute each independently.
    Pair p;
    // warp 0: claim x9 so it can be RAW-blocked later.
    REQUIRE(issue_alone(p, 0, alu(9)));
    // warp 1: park at a barrier.
    p.no_heads();
    p.head(1, barrier());
    p.cycle();
    // warp 2: enter a branch shadow.
    p.no_heads();
    p.head(2, branch(1u << 8));
    p.cycle();
    // warp 3: retire.
    p.d.deact_valid_q = 1;
    p.d.deact_warp_q = 3;
    p.cycle();
    p.d.deact_valid_q = 0;
    // warp 4: raise its tensor counter so a TWAIT holds.
    p.no_heads();
    p.head(4, tmma(0));
    p.cycle();

    p.no_heads();
    p.head(0, alu_srcs(0, 9, 0));   // SCOREBOARD
    p.head(1, alu(0));              // AT_BARRIER
    p.head(2, alu(0));              // BRANCH_SHADOW
    p.head(3, alu(0));              // INACTIVE
    p.head(4, twait(0));            // AT_TWAIT
    // warp 5 offers nothing            -> BUFFER_EMPTY
    p.head(6, alu(0));              // one of these issues, the other loses
    p.head(7, alu(0));
    p.cycle();

    CHECK(p.diag(0) == ISO_SCOREBOARD);
    CHECK(p.diag(1) == ISO_AT_BARRIER);
    CHECK(p.diag(2) == ISO_BRANCH_SHADOW);
    CHECK(p.diag(3) == ISO_INACTIVE);
    CHECK(p.diag(4) == ISO_AT_TWAIT);
    CHECK(p.diag(5) == ISO_BUFFER_EMPTY);
    const bool six_won = p.diag(6) == ISO_ISSUED;
    if (six_won) {
        CHECK(p.diag(7) == ISO_READY_NOT_SELECTED);
    } else {
        CHECK(p.diag(6) == ISO_READY_NOT_SELECTED);
        CHECK(p.diag(7) == ISO_ISSUED);
    }
}

TEST_CASE("WarpScheduler: ECALL dispatches rather than being issue-consumed",
          "[rtl][warp_scheduler]") {
    // §6.5: ECALL flows to operand collection, where the whole-warp
    // retirement is applied — it is the one SYSTEM op that is not consumed at
    // issue.
    Pair p;
    p.no_heads();
    p.head(3, ecall());
    p.cycle();
    REQUIRE(p.issued());
    CHECK(p.issued_warp() == 3u);
    CHECK(p.bundle_unit() == static_cast<uint32_t>(Unit::kSystem));
    // Nothing is reserved and nothing is claimed for it.
    CHECK(p.pending(3) == 0u);
}
