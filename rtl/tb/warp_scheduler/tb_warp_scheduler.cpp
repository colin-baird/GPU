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
// `WarpScheduler`. The cycle arithmetic is written out at each arm so a reader
// can re-derive it from the spec text alone.
//
// ---------------------------------------------------------------------
// THE CYCLE MODEL THESE ARMS ARE WRITTEN AGAINST — THREE RANKS
//
//   during N    ELIG.   every warp's eligibility is evaluated for BOTH head-face
//                       entries, producing a verdict PAIR per warp.
//   during N+1  SELECT. each warp's live verdict is picked out of its pair
//                       (hd1's when the previous cycle's selection popped that
//                       warp, hd0's otherwise), conjoined with the live terms
//                       and resolved by the round-robin. THE BUFFER POP PULSES
//                       HERE, and this is the cycle `popped()`/`issued()`
//                       report.
//   during N+2  ACT.    the scoreboard set/increment faces, the bitmap
//                       reservation, the countdown arming, the SHLD deadline.
//   during N+3          the issue face stands (`is_valid_q` + `is_bundle_q`).
//
// THE RETIMING RULE EVERY ARM BELOW FOLLOWS: a face placed on cycle N is
// SELECTABLE AT N+1, NOT AT N. Each arm therefore runs one `prime()` cycle —
// the ELIG rank — between placing a head and the cycle it expects a decision.
// Sustained throughput is unchanged at one issue per cycle; that is exactly
// what the two-deep face buys, and the first arm below is the one that proves
// it.
//
// §4.7 ANCHORS. Every offset is measured FROM THE ELIG CYCLE, which is the
// three-rank stage's anchor point, and each is the spec's own derivation plus
// this stage's registered edges: the spec derives its table against THREE
// registered issue-path edges (§4.7: ALU 6 = the ALU's three stage boundaries
// plus those edges), and the three-rank stage has FIVE
// (elig -> select -> act/issue-face -> operand collect -> dispatch), so every
// entry is the spec's plus two:
//     ALU 8   MULTIPLY 15   SFU 28   DIVIDE 279   SHLD 14   POP_OFF_SHLD 9
//     BITMAP_LEN 280 (= 1 + the divide's)   DIV_TRAVEL_WINDOW 5
// The DIFFERENCES between offsets are what the collision arms turn on, and
// those are untouched: ALU-vs-MULTIPLY still 7, ALU-vs-SFU 20, ALU-vs-DIVIDE
// 271, MULTIPLY-vs-SHLD still 1.
//
// COUNTDOWN ARMING is the unit's spacing MINUS TWO, because the ACT rank arms
// two cycles after the ELIG evaluation and the depth-2 bypass covers both
// intervening cycles. The per-unit spacings themselves are §4.3's and are
// unchanged (ALU 0, MULTIPLY 8, SFU 24, LDST 4; DIVIDE's travel window 5).
//
// THE DEPTH-2 BYPASS. A candidate evaluated at ELIG cycle E must respect two
// records neither of which is in committed state: the one whose ELIG was E-2
// (in the ACT rank during E) and the one whose ELIG was E-1 (still forming in
// the SELECT rank during E). The arms below drive every bypassed term at BOTH
// depths — "spacing 1" meaning the candidate's ELIG is one cycle after the
// producer's, "spacing 2" two cycles after — and each has a NEGATIVE CONTROL
// at the same spacing where the term must NOT block. A bypass that blocks too
// broadly is as wrong as one that blocks too narrowly, and only the negative
// control catches it.
//
// CONSERVATIVE STALENESS IS DELIBERATE AND IS PINNED HERE. Because eligibility
// is registered a rank early, a gate a PRODUCER frees is honored one cycle
// late: a `cmt_*` pending clear, an outstanding-counter decrement, an occupancy
// take, a `dv_busy_q` fall, and a buffer going empty -> non-empty. All are in
// the refuse direction, none can produce an issue that should have been
// refused, and each is pinned below so it cannot drift. `par_conflict` is the
// one producer term read LIVE in the SELECT rank, because it moves in both
// directions; that too has its own arm.
//
// ---------------------------------------------------------------------
// THE DRIVER'S BUFFER MODEL
//
// The face is genuinely two deep: each warp owns a deque and the driver
// presents hd0 = front, hd1 = second, popping on the captured `hd_pop` after
// each edge. `head()` is a STICKY entry — an endless supply of one instruction,
// presented as both hd0 and hd1, which reproduces the old one-deep
// re-presentation semantics exactly; `one()` is a buffer holding a single
// instruction (hd0 valid, hd1 invalid), which pops once and then legitimately
// goes empty; `feed()`/`head2()` queue distinct successors. Every cycle asserts
// the D4 producer contract (`issue_tb::check_advance`): hd1 of the popping
// cycle must be hd0 of the next.
//
// The contract points these arms exist to pin:
//
//   1. ONE ISSUE PER CYCLE, THREE RANKS. A face placed at N is evaluated at N,
//      selected at N+1, acts at N+2 and stands on the issue face at N+3 — and
//      a new warp is still selected on EVERY non-frozen cycle, including
//      consecutive instructions of ONE warp out of the two-deep face.
//   2. THE GATE ORDER IS THE SPEC'S. Each gate class is driven at least once
//      and identified by its own diagnostic code, so a reordered conjunction
//      shows up as the wrong code even when eligibility agrees.
//   3. LOOSE ROUND ROBIN. The pointer advances every non-frozen cycle
//      regardless of what issued (or whether anything did), and the scan
//      takes the FIRST eligible warp from the pointer, not the pointer's warp.
//   4. THE BITMAP IS BINDING AND ITS OFFSETS ARE §4.7'S. A second op whose
//      predicted writeback cycle is already claimed is refused — including the
//      divide-vs-ALU case 271 cycles apart, and the MULTIPLY-vs-SHLD pair one
//      cycle apart, which is the only pair the in-flight bypass has to carry.
//   5. THE FREEZE IS TOTAL AND THE SCOREBOARD IS OUTSIDE IT. On a frozen
//      cycle — `wb_stall_q` high — nothing in the scheduler moves, no rank
//      evaluates, and the issue face holds, while the scoreboard's completion
//      decrements land on schedule.
//   6. §8's SET RULE, INCLUDING THE ONE SUPPRESSION. `has_rd && rd != 0`,
//      minus a fully inactive GLOBAL LOAD — whose outstanding-LSU count is
//      still taken, because its entry-retire will still release it.
#include "catch.hpp"

#include "Vws_sb_pair.h"
#include "dispatch_tb_common.h"
#include "issue_tb_common.h"
#include "verilated.h"

#include <cstdint>
#include <cstring>
#include <deque>
#include <exception>
#include <initializer_list>
#include <vector>

using dispatch_tb::Unit;

// The entry packing, the two-deep face image and its producer contract, the
// per-class entry constructors and the diagnostic codes are the issue-side TB
// family's shared helpers (tb/issue_common/issue_tb_common.h); this file names
// them unqualified.
using namespace issue_tb;

namespace {

// ---- §4.7 offsets and §4.3 spacings, restated from issue_pkg ---------------
// Measured from the ELIG cycle (see the header's derivation).
constexpr int kOffAlu = 8;
constexpr int kOffMul = 15;
constexpr int kOffSfu = 28;
constexpr int kOffDiv = 279;
constexpr int kOffShld = 14;
constexpr int kSpacingMul = 8;
constexpr int kSpacingSfu = 24;
constexpr int kSpacingLdst = 4;
constexpr int kDivTravelWindow = 5;

// The four occupancy caps the pair is elaborated with (ws_sb_pair's defaults,
// each its producer's own depth).
constexpr int kLdstFifoEntries = 4;
constexpr int kSmemFifoDepth = 4;
constexpr int kTensorFifoDepth = 128;
constexpr int kCopyFifoDepth = 16;
constexpr int kGatherEntries = 4;

// THE OCCUPANCY MARGIN (§4.3). All four gates are resolved one rank early off
// committed state, which leaves them blind to the decision taken beside them:
// no rank can read a winner that has not been picked yet. Each gate therefore
// demands room for its candidate PLUS ONE unseen concurrent take, so a lone op
// needs TWO free entries to issue where the exact threshold needed one. The
// margin only ever delays — nothing issues earlier than the exact gate would,
// and nothing issues that it would refuse.
constexpr int kOccMarginFree = 2;

// The three §8 pending bits that ride beside one entry, out of a warp's
// pending word: `instr_buffer`'s face packing (issue_pkg's IB_PEND_* field
// order), which the TB stands in for here.
uint32_t pend_bits(uint32_t word, const Entry& e) {
    return (((word >> e.rs1) & 1u) << 0) | (((word >> e.rs2) & 1u) << 1) |
           (((word >> e.rd) & 1u) << 2);
}

// ---- the DUT driver --------------------------------------------------------

class Pair {
public:
    Vws_sb_pair d;

    // Index of the NEXT cycle to run. Arms with explicit §4.7 arithmetic name
    // their ELIG cycles against this rather than counting `cycle()` calls.
    uint64_t cyc = 0;

    // ---- the instruction-buffer model the TB stands in for (D4) -----------
    // One deque per warp, presented two deep and advanced by one on `hd_pop`.
    std::deque<Entry> buf[kNumWarps];
    bool sticky[kNumWarps] = {};
    Entry sticky_e[kNumWarps];
    uint32_t mask[kNumWarps] = {};

    // ---- the §8 scoreboard, mirrored, because the TB IS the buffer --------
    // In the machine the instruction buffer keeps three pending bits beside
    // every entry it holds and presents them on `hd*_pend_q`; the buffer is
    // not composed here, so the TB maintains the same value and drives the
    // same face. The contract is `instr_buffer.sv`'s: what stands during
    // cycle N is `pending(N-1) & ~clr(N-1)` at the entry's three register
    // fields — the committed word with the PREVIOUS cycle's clear applied and
    // WITHOUT its set, which the scheduler's own `set_prev` register supplies.
    // Hence the one-cycle asymmetry below: the mirror takes its clears from
    // the TB's own `cmt_*` drive of cycle N and its sets from the DUT's
    // observed `sb_set_*` of cycle N, and the value SAVED for cycle N+1 is the
    // one taken before that cycle's set is folded in.
    uint32_t sb_mirror[kNumWarps] = {};  // pending(N) at the head of cycle N
    uint32_t sb_masked[kNumWarps] = {};  // pending(N-1) & ~clr(N-1)

    Face face;        // what we presented this cycle
    Face prev_face;   // ... and the cycle before, for the advance obligation
    uint32_t prev_pop = 0;
    bool have_prev = false;

    // Captured at each settle(), because both are COMBINATIONAL faces that
    // stand only during their own cycle: the SELECT rank's buffer pop, and the
    // ACT rank's scoreboard set/increment faces (which belong to the decision
    // selected one cycle earlier).
    bool dec_valid = false;
    uint32_t dec_warp = 0;
    Entry dec_entry;
    bool dec_dispatch = false;
    bool cap_set_en = false;
    uint32_t cap_set_warp = 0;
    uint32_t cap_set_reg = 0;
    bool cap_tinc = false;
    bool cap_cinc = false;
    bool cap_linc = false;
    uint32_t cap_linc_warp = 0;

    Pair() {
        for (int w = 0; w < kNumWarps; w++) mask[w] = 0xFFFFFFFFu;
        zero_inputs();
        reset();
    }

    void zero_inputs() {
        d.hd0_valid_q = 0;
        d.hd1_valid_q = 0;
        d.hd0_pend_q = 0;
        d.hd1_pend_q = 0;
        for (int i = 0; i < kEntWords; i++) {
            d.hd0_entry_q[i] = 0;
            d.hd1_entry_q[i] = 0;
        }
        for (int w = 0; w < kNumWarps; w++) d.mask_q[w] = 0xFFFFFFFFu;
        d.deact_valid_q = 0;
        d.deact_warp_q = 0;
        d.lch_valid = 0;
        d.lch_warps = 0;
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
        d.wb_stall_q = 0;
        d.cmt_valid_q = 0;
        d.cmt_warp_q = 0;
        d.cmt_dest_q = 0;
        d.tcomp_valid = 0;
        d.tcomp_warp = 0;
        d.ccomp_valid_q = 0;
        d.ccomp_warp_q = 0;
        d.gdec_valid = 0;
        d.gdec_warp = 0;
        d.gxd_valid_q = 0;
        d.gxd_warp_q = 0;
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

    // ---- the head face ------------------------------------------------------

    // "This warp presents `e` indefinitely": an endless supply of one
    // instruction, so the face is hd0 = hd1 = e and a pop is immediately
    // refilled. Reproduces the one-deep re-presentation the earlier face had.
    void head(int w, const Entry& e) {
        sticky[w] = true;
        sticky_e[w] = e;
        buf[w].clear();
        buf[w].push_back(e);
        buf[w].push_back(e);
    }

    // A buffer holding exactly ONE instruction: hd0 valid, hd1 invalid, so it
    // pops once and then legitimately goes empty (§4.2's own words).
    void one(int w, const Entry& e) {
        sticky[w] = false;
        buf[w].clear();
        buf[w].push_back(e);
    }

    // A distinct successor behind the head — the shape every intra-face arm
    // (the verdict pair, the same-warp bypass) needs.
    void head2(int w, const Entry& e0, const Entry& e1) {
        sticky[w] = false;
        buf[w].clear();
        buf[w].push_back(e0);
        buf[w].push_back(e1);
    }

    void feed(int w, std::initializer_list<Entry> es) {
        sticky[w] = false;
        buf[w].clear();
        for (const Entry& e : es) buf[w].push_back(e);
    }

    void feed(int w, const std::vector<Entry>& es) {
        sticky[w] = false;
        buf[w].clear();
        for (size_t i = 0; i < es.size(); i++) buf[w].push_back(es[i]);
    }

    // Clear the whole head face (nothing is a candidate). Legal only where no
    // warp owes an advance — the contract check below is what proves it.
    void no_heads() {
        for (int w = 0; w < kNumWarps; w++) {
            sticky[w] = false;
            buf[w].clear();
        }
    }

    // ---- one cycle ----------------------------------------------------------

    // Present the face and settle the combinational cone. After this the
    // COMBINATIONAL outputs (hd_pop, the scoreboard write faces) reflect this
    // cycle's SELECT rank and the REGISTERED outputs still reflect the previous
    // cycle.
    void settle() {
        face.clear();
        uint32_t pend0 = 0;
        uint32_t pend1 = 0;
        for (int w = 0; w < kNumWarps; w++) {
            const size_t n = buf[w].size();
            face.set(w, n >= 1, n >= 1 ? buf[w][0] : Entry(),
                     n >= 2, n >= 2 ? buf[w][1] : Entry());
            d.mask_q[w] = mask[w];
            if (n >= 1) pend0 |= pend_bits(sb_masked[w], buf[w][0]) << (w * 3);
            if (n >= 2) pend1 |= pend_bits(sb_masked[w], buf[w][1]) << (w * 3);
        }
        d.hd0_pend_q = pend0;
        d.hd1_pend_q = pend1;
        if (have_prev) {
            const int bad = check_advance(prev_face, prev_pop, face);
            if (bad >= 0) {
                INFO("cycle " << cyc << " warp " << bad);
                FAIL("the TB broke the two-deep face contract: hd1 of a popping "
                     "cycle must be hd0 of the next");
            }
        }

        uint32_t words0[kEntWords];
        uint32_t words1[kEntWords];
        uint32_t valid0 = 0;
        uint32_t valid1 = 0;
        face.pack(words0, words1, valid0, valid1);
        for (int i = 0; i < kEntWords; i++) {
            d.hd0_entry_q[i] = words0[i];
            d.hd1_entry_q[i] = words1[i];
        }
        d.hd0_valid_q = valid0;
        d.hd1_valid_q = valid1;
        d.eval();

        // The SELECT rank's verdict for THIS cycle.
        prev_pop = d.hd_pop;
        dec_valid = d.hd_pop != 0;
        dec_warp = 0;
        for (int w = 0; w < kNumWarps; w++) {
            if ((d.hd_pop >> w) & 1u) dec_warp = static_cast<uint32_t>(w);
        }
        // THE WINNER IS ALWAYS THE LIVE HEAD (§4.3): the entry a pop consumes
        // is that warp's hd0 on the popping cycle. A pop of a warp whose buffer
        // the TB had already emptied is the other half of the producer
        // contract — a real instruction buffer drains only by issuing, so a
        // face that vanishes while a positive verdict stands is stimulus no
        // front end could produce.
        if (dec_valid && buf[dec_warp].empty()) {
            INFO("cycle " << cyc << " warp " << dec_warp);
            FAIL("the TB broke the two-deep face contract: the DUT selected a "
                 "warp whose buffer the TB had already emptied");
        }
        dec_entry = dec_valid ? face.e0[dec_warp] : Entry();
        // Whether that decision engages the operand collector at all is a
        // property of the instruction, not of the DUT: §2.5/§2.7.3/§4.8.1/§4.9
        // name the issue-consumed set, and the TB knows which entry it placed.
        dec_dispatch = dec_valid && !is_consumed(dec_entry);

        // The act rank's faces, belonging to the decision selected one cycle
        // earlier.
        cap_set_en = d.sb_set_en != 0;
        cap_set_warp = d.sb_set_warp;
        cap_set_reg = d.sb_set_reg;
        cap_tinc = d.tinc_en != 0;
        cap_cinc = d.cinc_en != 0;
        cap_linc = d.linc_en != 0;
        cap_linc_warp = d.linc_warp;

        // Advance the mirror over this cycle: clear first, save that value
        // for the next cycle's face, then fold in this cycle's set. That is
        // §8's clear-then-set order and the buffer's contract in one step.
        for (int w = 0; w < kNumWarps; w++) sb_masked[w] = sb_mirror[w];
        if (d.cmt_valid_q != 0 && d.cmt_dest_q != 0) {
            sb_masked[d.cmt_warp_q] &= ~(1u << d.cmt_dest_q);
        }
        for (int w = 0; w < kNumWarps; w++) sb_mirror[w] = sb_masked[w];
        if (d.sb_set_en != 0 && d.sb_set_reg != 0) {
            sb_mirror[d.sb_set_warp] |= (1u << d.sb_set_reg);
        }
    }

    // Take the clock edge; the registered outputs now reflect the settled
    // cycle, and the buffer advances by one on the pop it pulsed.
    // ---- the diagnostic port, one cycle behind -----------------------------
    // `diag_q` reports a cycle's outcomes at the SECOND edge after it: the
    // scan's raw verdicts register first and the code derives from flops the
    // cycle after. An expectation about the cycle just run is therefore
    // recorded where the check stands and verified against the port after
    // the next edge on which the scheduler RAN (`wb_stall_q` low, the panic
    // inhibit low) — a frozen edge holds both ranks, so it reports nothing.
    struct DiagExpect {
        int w;
        uint32_t code;
        int line;
    };
    std::vector<DiagExpect> diag_armed;

    void diag_expect(int w, uint32_t code, int line) {
        diag_armed.push_back({w, code, line});
    }

    void diag_drain() {
        for (const DiagExpect& e : diag_armed) {
            INFO("diag expectation recorded at line " << e.line << " for warp "
                                                    << e.w);
            CHECK(diag(e.w) == e.code);
        }
        diag_armed.clear();
    }

    // An expectation recorded by a test's last statement is only observable
    // one run edge later: take that edge here, unfrozen, before the DUT goes.
    ~Pair() {
        if (!diag_armed.empty() && std::uncaught_exceptions() == 0) {
            d.wb_stall_q = 0;
            d.panic_issue_inhibit = 0;
            advance();
        }
    }

    void advance() {
        const bool ran = !d.wb_stall_q && !d.panic_issue_inhibit;
        tick();
        d.eval();
        if (ran) diag_drain();
        if (dec_valid && !buf[dec_warp].empty()) {
            buf[dec_warp].pop_front();
            if (sticky[dec_warp]) {
                while (buf[dec_warp].size() < 2) {
                    buf[dec_warp].push_back(sticky_e[dec_warp]);
                }
            }
        }
        prev_face = face;
        have_prev = true;
        cyc++;
    }

    void cycle() {
        settle();
        advance();
    }

    void cycles(int n) {
        for (int i = 0; i < n; i++) cycle();
    }

    void run_until(uint64_t target) {
        while (cyc < target) cycle();
    }

    // THE ELIG RANK, run explicitly. A face placed this cycle is evaluated this
    // cycle and cannot be selected until the next one, so every arm that
    // expects a decision runs exactly one of these first. This is the whole of
    // the three-rank retiming as far as a scenario is concerned.
    void prime() { cycle(); }

    // Runs the ONE further cycle a decision needs before its ACT-rank effects
    // can be read — the issue face, the sidebands, the scoreboard planes and
    // the captured set/increment faces — with the head face cleared so no
    // successor is selected behind it.
    void settle_act() {
        no_heads();
        cycle();
    }

    // ---- observation --------------------------------------------------------
    // `popped()` is the SELECT rank's verdict for the cycle just run: a warp
    // was selected and its buffer advanced. `issued()` is the same decision
    // restricted to instructions that engage the operand collector. Every
    // schedule arm below is written against the SELECT cycle, one past the
    // ELIG cycle the §4.7 offsets are measured from.
    bool popped() const { return dec_valid; }
    bool issued() const { return dec_dispatch; }
    uint32_t issued_warp() const { return dec_warp; }
    // The ACT rank's registered issue face, two cycles behind a selection.
    bool face_valid() const { return d.is_valid_q != 0; }
    uint32_t face_warp() const {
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

// Runs the two cycles a single candidate needs — its ELIG rank and its SELECT
// rank — with exactly warp `w` presenting `e`, and returns whether it issued.
bool issue_alone(Pair& p, int w, const Entry& e) {
    p.no_heads();
    p.one(w, e);
    p.prime();
    p.cycle();
    return p.issued();
}

// ---- the depth-2 bypass harness --------------------------------------------
// Drives `first` on warp 0 with its ELIG at cycle E and `second` on warp 1 with
// its ELIG at E + `spacing`, and reports what warp 1's SELECT cycle
// (E + spacing + 1) did. `spacing` 1 exercises the SELECT-rank correction (the
// record still forming when the candidate is evaluated) and 2 the ELIG-rank
// bypass (the record in the ACT rank); 3 and beyond are carried by committed
// state. The caller pre-drives whatever producer pins the arm needs.
// The port is one cycle behind the decision (see `Pair::diag_expect`).
#define DIAG_EXPECT(p, w, code) (p).diag_expect((w), (code), __LINE__)

struct SpacingResult {
    bool popped;
    uint32_t diag;
};

SpacingResult run_spacing(Pair& p, const Entry& first, const Entry& second,
                          int spacing) {
    const uint64_t e = p.cyc;
    p.one(0, first);
    p.cycle();                       // E: warp 0's ELIG rank
    bool producer_selected = false;
    while (p.cyc < e + static_cast<uint64_t>(spacing)) {
        p.cycle();                   // E+1 is warp 0's SELECT rank
        if (p.popped() && p.issued_warp() == 0u) producer_selected = true;
    }
    p.one(1, second);                // presented from E+spacing on
    p.cycle();                       // E+spacing: warp 1's ELIG rank
    if (p.popped() && p.issued_warp() == 0u) producer_selected = true;
    INFO("the producer must have been selected at E+1");
    REQUIRE(producer_selected);
    p.cycle();                       // E+spacing+1: warp 1's SELECT rank
    SpacingResult r;
    r.popped = p.popped();
    p.cycle();                       // the port reports that cycle one edge later
    r.diag = p.diag(1);
    return r;
}

}  // namespace

// ===========================================================================
// Reset and the empty machine
// ===========================================================================

TEST_CASE("WarpScheduler: reset leaves nothing issued and no state claimed",
          "[rtl][warp_scheduler]") {
    Pair p;
    CHECK(p.popped() == false);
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
    p.prime();
    p.cycle();
    for (int w = 0; w < kNumWarps; w++) DIAG_EXPECT(p, w, ISO_BUFFER_EMPTY);
    CHECK(p.popped() == false);
    // The logical clock counts every non-frozen cycle whether or not anything
    // issued (§4.3: it is the reserved-SHLD deadline clock, not an issue
    // count).
    CHECK(p.d.logical_cycle_q == 2u);
}

// ===========================================================================
// The three ranks: evaluated at N, selected at N+1, acting at N+2, standing at
// N+3
// ===========================================================================

TEST_CASE("WarpScheduler: a face is evaluated at N, selected at N+1, acts at N+2 and stands at N+3",
          "[rtl][warp_scheduler]") {
    Pair p;
    p.no_heads();
    Entry e = alu_srcs(7, 3, 4);
    e.pc = 0x2000;
    e.op = 0x123;
    p.one(2, e);

    // N — ELIG. The face is evaluated this cycle and NOTHING is selected from
    // it: the verdict pair does not exist until this cycle's edge. This is the
    // negative half of the retiming rule, and the arm that fails if the
    // eligibility rank were folded back into the selection.
    p.settle();
    CHECK(p.d.hd_pop == 0u);
    CHECK(p.d.sb_set_en == 0);
    CHECK(p.face_valid() == false);
    p.advance();

    // N+1 — SELECT. The buffer pop pulses and the diagnostics record the
    // decision; nothing downstream has moved yet.
    p.settle();
    CHECK(p.d.hd_pop == (1u << 2));
    CHECK(p.d.sb_set_en == 0);
    CHECK(p.face_valid() == false);
    p.advance();
    CHECK(p.issued());
    CHECK(p.issued_warp() == 2u);
    DIAG_EXPECT(p, 2, ISO_ISSUED);
    CHECK(p.face_valid() == false);
    CHECK(p.pending(2) == 0u);

    // N+2 — ACT. The scoreboard set face stands and is latched at this
    // cycle's edge; the issue face is registered at the same edge.
    p.settle_act();
    CHECK(p.cap_set_en);
    CHECK(p.cap_set_warp == 2u);
    CHECK(p.cap_set_reg == 7u);
    CHECK(p.pending(2) == (1u << 7));

    // N+3 — the face stands, with every bundle field carried through.
    REQUIRE(p.face_valid());
    CHECK(p.face_warp() == 2u);
    CHECK(p.bundle_pc() == 0x2000u);
    CHECK(p.bundle_unit() == static_cast<uint32_t>(Unit::kAlu));
    CHECK(p.bundle_op() == 0x123u);
    CHECK(p.bundle_has_rd() == 1u);
    CHECK(p.bundle_rd() == 7u);
    CHECK(p.bundle_rs1() == 3u);
    CHECK(p.bundle_rs2() == 4u);
    CHECK(p.bundle_mask() == 0xFFFFFFFFu);
}

TEST_CASE("WarpScheduler: the three ranks are pipelined — one decision per cycle, sustained",
          "[rtl][warp_scheduler]") {
    // The split costs latency, not throughput: a new warp is selected on every
    // cycle while two earlier decisions are still in flight. Eight warps offer
    // x0 ALU ops (no bitmap reservation, so nothing but the scan decides), and
    // the machine must decide on every single cycle AND present a face on
    // every cycle once the pipeline has filled.
    Pair p;
    p.no_heads();
    for (int w = 0; w < kNumWarps; w++) p.head(w, alu(0));
    p.prime();
    p.cycle();
    REQUIRE(p.popped());
    p.cycle();
    REQUIRE(p.popped());
    for (int i = 0; i < 20; i++) {
        p.cycle();
        INFO("sustained cycle " << i);
        CHECK(p.popped());        // a decision every cycle
        CHECK(p.face_valid());    // and a face every cycle, two behind it
    }
}

TEST_CASE("WarpScheduler: ONE warp sustains one issue per cycle out of its two-deep face",
          "[rtl][warp_scheduler]") {
    // THE ARM THE TWO-DEEP FACE EXISTS FOR. With a one-deep face the ELIG rank
    // would describe the entry the SELECT rank pops, so the next cycle would
    // have to skip that warp and a single warp could issue only every OTHER
    // cycle — a throughput divergence from §4.3's one-issue-per-cycle stage.
    // With two entries the ELIG rank evaluates both and the SELECT rank picks
    // whichever the pop left live, so one warp's straight-line code issues on
    // twelve consecutive cycles.
    //
    // The twelve ops are mutually independent (distinct destinations, both
    // sources x0) so §8 cannot order them, and consecutive ELIG cycles put
    // their ALU offset-8 reservations on twelve consecutive absolute cycles,
    // so the §4.7 bitmap cannot either. Nothing but the ranks is under test.
    Pair p;
    p.no_heads();
    std::vector<Entry> prog;
    for (uint32_t r = 1; r <= 12; r++) prog.push_back(alu_srcs(r, 0, 0));
    p.feed(3, prog);
    p.prime();
    for (int i = 0; i < 12; i++) {
        p.cycle();
        INFO("consecutive same-warp issue " << i);
        REQUIRE(p.popped());
        CHECK(p.issued_warp() == 3u);
        DIAG_EXPECT(p, 3, ISO_ISSUED);
    }
    // The buffer really did empty: the thirteenth cycle has nothing to select,
    // and the warp says so rather than replaying its last entry.
    p.cycle();
    CHECK(p.popped() == false);
    DIAG_EXPECT(p, 3, ISO_BUFFER_EMPTY);
}

TEST_CASE("WarpScheduler: exactly one warp issues per cycle",
          "[rtl][warp_scheduler]") {
    Pair p;
    p.no_heads();
    for (int w = 0; w < kNumWarps; w++) p.head(w, alu(0));
    p.prime();
    p.settle();
    // A single pop bit — the whole cycle's issue budget.
    uint32_t pops = p.d.hd_pop;
    CHECK(pops != 0u);
    CHECK((pops & (pops - 1)) == 0u);
    p.advance();
    p.advance();                          // the port is one cycle behind
    int issued_count = 0;
    for (int w = 0; w < kNumWarps; w++) {
        if (p.diag(w) == ISO_ISSUED) issued_count++;
        else CHECK(p.diag(w) == ISO_READY_NOT_SELECTED);
    }
    CHECK(issued_count == 1);
}

// ===========================================================================
// The verdict PAIR and its live selection (§4.3)
// ===========================================================================

TEST_CASE("WarpScheduler: the SELECT rank picks hd1's verdict after a pop and hd0's otherwise",
          "[rtl][warp_scheduler]") {
    // The pair is two INDEPENDENT verdicts, not one. Warp 0's hd0 writes x9 and
    // its hd1 reads x9, so the two entries of one face have DIFFERENT
    // eligibility at the same ELIG cycle (§8's RAW rule applies to the
    // successor alone). The first selection must take hd0's verdict — nothing
    // popped the cycle before — and the second must take hd1's, which is the
    // blocked one.
    Pair p;
    p.no_heads();
    p.head2(0, alu(9), alu_srcs(0, 9, 0));
    p.prime();
    p.cycle();
    REQUIRE(p.popped());                 // hd0's verdict: eligible
    CHECK(p.issued_warp() == 0u);
    DIAG_EXPECT(p, 0, ISO_ISSUED);
    p.cycle();
    CHECK(p.popped() == false);          // hd1's verdict: RAW on hd0's rd
    DIAG_EXPECT(p, 0, ISO_SCOREBOARD);
}

TEST_CASE("WarpScheduler: the pair is SELECTED, never ORed — a blocked head hides its successor",
          "[rtl][warp_scheduler]") {
    // The mirror image, and the arm that catches a SELECT rank that reduced the
    // pair with an OR instead of a live pick: hd0 is RAW-blocked and hd1 is
    // perfectly eligible, but hd1 is not the live entry and §4.2's buffer is
    // in-order, so NOTHING may issue from this warp until hd0 does.
    Pair p;
    // Claim x9 with a committed writer on warp 0 first.
    REQUIRE(issue_alone(p, 0, alu(9)));
    p.settle_act();
    REQUIRE(p.pending(0) == (1u << 9));

    p.no_heads();
    p.head2(0, alu_srcs(0, 9, 0), alu(3));   // hd0 blocked on x9, hd1 free
    p.prime();
    for (int i = 0; i < 4; i++) {
        p.cycle();
        INFO("blocked-head cycle " << i);
        CHECK(p.popped() == false);
        DIAG_EXPECT(p, 0, ISO_SCOREBOARD);
    }
    // Once the head's dependency clears, the head goes first and the successor
    // follows it on the very next cycle.
    p.d.cmt_valid_q = 1;
    p.d.cmt_warp_q = 0;
    p.d.cmt_dest_q = 9;
    p.cycle();
    p.d.cmt_valid_q = 0;
    CHECK(p.pending(0) == 0u);
    p.cycle();                       // the first ELIG that sees the clear
    CHECK(p.popped() == false);
    p.cycle();
    REQUIRE(p.popped());
    CHECK(p.bundle_rd() != 3u);      // the face still carries the earlier op
    p.cycle();
    REQUIRE(p.popped());             // the successor, one cycle behind it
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
    // The pointer starts at 0 and advanced once per cycle since reset; run the
    // ELIG rank and one selection to learn where it stands, then check the next
    // 16 are consecutive.
    p.prime();
    p.cycle();
    const uint32_t first = p.issued_warp();
    for (int i = 1; i <= 16; i++) {
        p.cycle();
        REQUIRE(p.popped());
        CHECK(p.issued_warp() == ((first + i) % kNumWarps));
    }
}

TEST_CASE("WarpScheduler: the pointer advances on idle and issue-consumed cycles",
          "[rtl][warp_scheduler]") {
    // §4.3: "the RR pointer always advances ... regardless of which warp (if
    // any) actually issued". Two arms: an idle stretch and an issue-consumed
    // stretch must both rotate the scan base by exactly the number of non-frozen
    // cycles that elapsed — the ELIG rank included, since it is a cycle like
    // any other.
    // Each measurement presents all eight warps (so the winner IS the pointer),
    // takes one selection, and then lets the other seven ISSUE — the only legal
    // way a head face may go empty, since §4.2's buffer drains by popping and
    // never by vanishing. That matters more under three ranks than it did under
    // two: a warp evaluated as eligible is selected on the NEXT cycle, so a
    // face withdrawn in between would be stimulus no front end could produce.
    Pair p;
    p.no_heads();
    auto present_all = [&p]() {
        for (int w = 0; w < kNumWarps; w++) p.one(w, alu(0));
        p.prime();
    };
    auto drain_rest = [&p]() {
        for (int i = 0; i < kNumWarps - 1; i++) {
            p.cycle();
            REQUIRE(p.popped());
        }
    };

    present_all();
    p.cycle();
    REQUIRE(p.popped());
    const uint32_t base = p.issued_warp();
    const uint64_t s = p.cyc - 1;    // the cycle that selected `base`
    drain_rest();

    // Three IDLE cycles, then a fresh measurement: the winner must have rotated
    // by exactly the number of non-frozen cycles that elapsed, ELIG ranks and
    // idle cycles counting alike.
    p.cycles(3);
    present_all();
    p.cycle();
    REQUIRE(p.popped());
    const uint64_t t = p.cyc - 1;
    CHECK(p.issued_warp() ==
          static_cast<uint32_t>((base + (t - s)) % kNumWarps));
    drain_rest();

    // Three ISSUE-CONSUMED cycles (TMEMBASE: no dispatch output, but each takes
    // the cycle's issue slot and rotates the pointer), then the same
    // measurement against the same base.
    p.feed(0, {tmembase(1), tmembase(2), tmembase(3)});
    p.prime();
    for (int i = 0; i < 3; i++) {
        p.cycle();
        INFO("issue-consumed cycle " << i);
        REQUIRE(p.popped());
        CHECK(p.issued() == false);     // consumed: no dispatch face
    }
    present_all();
    p.cycle();
    REQUIRE(p.popped());
    const uint64_t u = p.cyc - 1;
    CHECK(p.issued_warp() ==
          static_cast<uint32_t>((base + (u - s)) % kNumWarps));
}

TEST_CASE("WarpScheduler: the scan takes the first eligible warp, not the pointer's",
          "[rtl][warp_scheduler]") {
    // The "loose" half of loose round robin: only warp 5 is ready, so it
    // issues on every cycle no matter where the pointer stands.
    Pair p;
    p.no_heads();
    p.head(5, alu(0));
    p.prime();
    for (int i = 0; i < kNumWarps + 3; i++) {
        p.cycle();
        REQUIRE(p.popped());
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
    p.settle_act();
    CHECK(p.cap_set_en == false);
    CHECK(p.pending(1) == 0u);
}

TEST_CASE("WarpScheduler: MULTIPLY at 15 and ALU at 8 collide on one slot",
          "[rtl][warp_scheduler]") {
    // §4.7's offsets: a MULTIPLY evaluated at ELIG cycle M claims absolute
    // writeback cycle M+15; an ALU evaluated at A claims A+8. They name the
    // same cycle when A = M+7, and the bitmap must refuse the second. Seven
    // cycles apart is far enough that the COMMITTED bitmap bit carries it — the
    // adjacent case, which the in-flight bypass owns instead, is the
    // MULTIPLY-then-SHLD pair below.
    Pair p;
    p.no_heads();
    const uint64_t m = p.cyc;
    p.one(0, unit_op(Unit::kMultiply, 5));
    p.prime();                                  // M: the multiply's ELIG
    p.cycle();                                  // M+1: selected
    REQUIRE(p.popped());
    p.cycle();                                  // M+2: its ACT rank
    p.settle();
    REQUIRE(p.face_valid());                    // M+3: its face stands
    CHECK(p.bundle_unit() == static_cast<uint32_t>(Unit::kMultiply));
    p.advance();

    p.run_until(m + (kOffMul - kOffAlu));       // idle to the ALU's ELIG cycle
    p.one(1, alu(9));
    p.cycle();                                  // M+7: the ALU's ELIG
    p.cycle();                                  // M+8: refused
    CHECK(p.popped() == false);
    DIAG_EXPECT(p, 1, ISO_UNIT_BUSY_ALU);

    // One cycle later the ALU aims at the next slot, which is free.
    p.cycle();
    REQUIRE(p.popped());
    CHECK(p.issued_warp() == 1u);
}

TEST_CASE("WarpScheduler: SFU at 28 collides with a later ALU on one slot",
          "[rtl][warp_scheduler]") {
    // SFU offset 28 vs ALU offset 8: the ALU evaluated 20 cycles later collides.
    Pair p;
    p.no_heads();
    const uint64_t s = p.cyc;
    p.one(0, unit_op(Unit::kSfu, 4));
    p.prime();
    p.cycle();
    REQUIRE(p.popped());

    p.no_heads();
    p.run_until(s + (kOffSfu - kOffAlu));
    p.one(1, alu(9));
    p.cycle();
    p.cycle();
    CHECK(p.popped() == false);
    DIAG_EXPECT(p, 1, ISO_UNIT_BUSY_ALU);
    p.cycle();
    CHECK(p.popped());
}

TEST_CASE("WarpScheduler: DIVIDE at 279 collides with a later ALU on one slot",
          "[rtl][warp_scheduler]") {
    // The divide reserves its WORST-CASE slot at ELIG + 279 (§4.6/§4.7), so an
    // ALU evaluated 271 cycles later aims at the same absolute cycle. This is
    // the longest-range entry in the bitmap and the reason it is 280 slots
    // long.
    Pair p;
    p.no_heads();
    const uint64_t v = p.cyc;
    p.one(0, unit_op(Unit::kDivide, 3));
    p.prime();
    p.cycle();
    REQUIRE(p.popped());

    // The divide unit reports busy for the whole run so no second divide can
    // be attempted; the ALU is a different unit and is unaffected by it.
    p.d.dv_busy_q = 1;
    p.no_heads();
    p.cycle();
    p.settle();
    REQUIRE(p.face_valid());
    CHECK(p.bundle_unit() == static_cast<uint32_t>(Unit::kDivide));
    p.advance();

    p.run_until(v + (kOffDiv - kOffAlu));
    p.one(1, alu(9));
    p.cycle();
    p.cycle();
    CHECK(p.popped() == false);
    DIAG_EXPECT(p, 1, ISO_UNIT_BUSY_ALU);
    p.cycle();
    REQUIRE(p.popped());
    CHECK(p.issued_warp() == 1u);
}

// ===========================================================================
// Per-unit spacing countdowns (§4.3)
// ===========================================================================

TEST_CASE("WarpScheduler: MULTIPLY issues space by 8 cycles",
          "[rtl][warp_scheduler]") {
    // §4.3: the multiply's lane front end holds one op while the warp drains
    // through ceil(32/4) = 8 groups, so consecutive issues space by 8. The
    // countdown itself is armed at the ACT rank with 8 - 2 and the two cycles
    // it does not cover are the depth-2 bypass's; the observable spacing is the
    // spec's 8 either way.
    Pair p;
    p.no_heads();
    p.head(0, unit_op(Unit::kMultiply, 0));
    p.prime();
    p.cycle();
    REQUIRE(p.popped());
    for (int i = 1; i < kSpacingMul; i++) {
        p.cycle();
        INFO("cycle after the first multiply: " << i);
        CHECK(p.popped() == false);
        DIAG_EXPECT(p, 0, ISO_UNIT_BUSY_MULTIPLY);
    }
    p.cycle();
    CHECK(p.popped());
}

TEST_CASE("WarpScheduler: SFU issues space by its 24-cycle occupancy",
          "[rtl][warp_scheduler]") {
    Pair p;
    p.no_heads();
    p.head(0, unit_op(Unit::kSfu, 0));
    p.prime();
    p.cycle();
    REQUIRE(p.popped());
    for (int i = 1; i < kSpacingSfu; i++) {
        p.cycle();
        INFO("cycle after the first SFU op: " << i);
        CHECK(p.popped() == false);
        DIAG_EXPECT(p, 0, ISO_UNIT_BUSY_SFU);
    }
    p.cycle();
    CHECK(p.popped());
}

TEST_CASE("WarpScheduler: the ALU has no input-side structural gate",
          "[rtl][warp_scheduler]") {
    // §4.3: the fully-pipelined ALU has iteration latency 0 and is limited
    // only by the writeback bitmap — so a stream of x0 ALU ops issues every
    // single cycle.
    Pair p;
    p.no_heads();
    p.head(0, alu(0));
    p.prime();
    for (int i = 0; i < 12; i++) {
        p.cycle();
        INFO("back-to-back ALU cycle " << i);
        CHECK(p.popped());
    }
}

TEST_CASE("WarpScheduler: the LDST addr-gen cadence is 4 and is shared by both paths",
          "[rtl][warp_scheduler]") {
    // §4.3: the address-generation stage holds one op of EITHER path, so a
    // shared-memory op is spaced against a global one by the same countdown.
    Pair p;
    p.no_heads();
    p.one(0, gstore());
    p.prime();
    // Now offer a SHARED store from another warp, evaluated from the cycle the
    // global one is selected: it must wait out the same countdown.
    p.one(1, shst());
    p.cycle();
    REQUIRE(p.popped());
    CHECK(p.issued_warp() == 0u);
    for (int i = 1; i < kSpacingLdst; i++) {
        p.cycle();
        INFO("cycle after the global store: " << i);
        CHECK(p.popped() == false);
        DIAG_EXPECT(p, 1, ISO_UNIT_BUSY_LDST);
    }
    p.cycle();
    CHECK(p.popped());
    CHECK(p.issued_warp() == 1u);
}

TEST_CASE("WarpScheduler: DIVIDE is gated by the travel window, then by busy",
          "[rtl][warp_scheduler]") {
    // §4.3: the gate is `countdown OR busy_q`, with the countdown pinned at
    // exactly the elig->accept travel window — the registered edges
    // elig -> select -> act -> operand collect -> unit, during which the unit's
    // busy bit is not yet observable. An evaluation at N reaches the unit's
    // face at N+4 and its busy bit is observable from N+5, so the window covers
    // N+1..N+4 and hands off at N+5. With busy_q held low (an unrealistic unit,
    // but the point is to isolate the countdown) the second divide is therefore
    // refused on exactly 4 evaluations, the first two of them by the depth-2
    // bypass rather than by the countdown the ACT rank has not armed yet.
    Pair p;
    p.no_heads();
    p.head(0, unit_op(Unit::kDivide, 0));
    p.prime();
    p.cycle();
    REQUIRE(p.popped());
    for (int i = 1; i < kDivTravelWindow; i++) {
        p.cycle();
        INFO("travel-window cycle " << i);
        CHECK(p.popped() == false);
        DIAG_EXPECT(p, 0, ISO_UNIT_BUSY_DIVIDE);
    }
    p.cycle();
    CHECK(p.popped());

    // With busy_q asserted the gate holds indefinitely past the window.
    p.d.dv_busy_q = 1;
    p.cycles(6);
    CHECK(p.popped() == false);
    DIAG_EXPECT(p, 0, ISO_UNIT_BUSY_DIVIDE);

    // ... and its FALL is honored one cycle late, by construction: the first
    // cycle the freed busy bit is visible is an ELIG cycle, so the issue it
    // permits lands on the SELECT cycle after it. Conservative — never an
    // issue that should have been refused.
    p.d.dv_busy_q = 0;
    p.cycle();
    CHECK(p.popped() == false);
    DIAG_EXPECT(p, 0, ISO_UNIT_BUSY_DIVIDE);
    p.cycle();
    CHECK(p.popped());
}

// ===========================================================================
// The depth-2 bypass, term by term, at both depths and with negative controls
// ===========================================================================

TEST_CASE("WarpScheduler: a unit countdown blocks at both bypass depths, and only its own unit",
          "[rtl][warp_scheduler]") {
    // Each unit's countdown is armed at the ACT rank two cycles after the
    // evaluation it belongs to, so the two intervening evaluations are the
    // bypass's: spacing 1 is the SELECT-rank correction against the record
    // still forming, spacing 2 the ELIG-rank bypass against the record in the
    // ACT rank. Every op here has an x0 destination, so no bitmap slot is
    // reserved anywhere and the countdown is the only term in play.
    struct Arm {
        Unit unit;
        uint32_t code;
    };
    const Arm arms[4] = {
        {Unit::kMultiply, ISO_UNIT_BUSY_MULTIPLY},
        {Unit::kSfu, ISO_UNIT_BUSY_SFU},
        {Unit::kLdst, ISO_UNIT_BUSY_LDST},
        {Unit::kDivide, ISO_UNIT_BUSY_DIVIDE},
    };
    for (int a = 0; a < 4; a++) {
        for (int spacing = 1; spacing <= 2; spacing++) {
            INFO("unit " << static_cast<int>(arms[a].unit)
                         << " spacing " << spacing);
            Pair p;
            p.no_heads();
            const Entry op = arms[a].unit == Unit::kLdst
                                 ? gstore()
                                 : unit_op(arms[a].unit, 0);
            const SpacingResult r = run_spacing(p, op, op, spacing);
            CHECK(r.popped == false);
            CHECK(r.diag == arms[a].code);
        }
    }

    // THE NEGATIVE CONTROL. The same spacings with the SECOND op on a different
    // unit: every countdown is per unit (§4.3 arms `unit_busy_[]` for the unit
    // the op went to), so an SFU op one cycle behind a MULTIPLY — and a
    // MULTIPLY one cycle behind an LDST, a DIVIDE and an SFU — must issue on
    // schedule. A bypass that ORed the records into a single "something is in
    // flight" term would pass every arm above and fail every one of these.
    const Unit second[4] = {Unit::kSfu, Unit::kMultiply, Unit::kMultiply,
                            Unit::kMultiply};
    const Unit firsts[4] = {Unit::kMultiply, Unit::kSfu, Unit::kLdst,
                            Unit::kDivide};
    for (int a = 0; a < 4; a++) {
        for (int spacing = 1; spacing <= 2; spacing++) {
            INFO("negative control: " << static_cast<int>(firsts[a]) << " then "
                                      << static_cast<int>(second[a])
                                      << " spacing " << spacing);
            Pair p;
            p.no_heads();
            const Entry first = firsts[a] == Unit::kLdst
                                    ? gstore()
                                    : unit_op(firsts[a], 0);
            const SpacingResult r =
                run_spacing(p, first, unit_op(second[a], 0), spacing);
            CHECK(r.popped);
            CHECK(r.diag == ISO_ISSUED);
        }
    }
}

TEST_CASE("WarpScheduler: the tensor-FIFO gate counts both in-flight records",
          "[rtl][warp_scheduler]") {
    // §4.3's occupancy gate is `committed depth + in transit + 1 > cap`,
    // resolved a rank early off committed state and therefore blind to the
    // decision taken beside it — so it demands room for the candidate PLUS ONE
    // unseen concurrent take. At spacings 1 and 2 the in-transit term is a
    // record that has not reached the running counter yet, and the two depths
    // account for it differently: the spacing-2 producer is a REGISTERED
    // record the gate reads exactly, on top of the margin; the spacing-1
    // producer IS the concurrent take the margin stands in for.

    // THE MARGIN BOUNDARY, swept from both sides: a lone TMMA is refused with
    // the FIFO full and with ONE slot free, and issues from TWO free slots on.
    // The sweep straddles the threshold, so it fails if the margin is ever
    // widened to two entries or narrowed to the exact `+ 1 > cap` threshold.
    for (int free_slots = 0; free_slots <= 3; free_slots++) {
        INFO("tensor gate with " << free_slots << " slots free");
        Pair p;
        p.d.ten_size_q = kTensorFifoDepth - free_slots;
        CHECK(issue_alone(p, 0, tmma(0)) == (free_slots >= kOccMarginFree));
    }
    // AT SPACING 2 the producer is record A, whose increment the gate reads as
    // a flop, so it costs a slot ON TOP of the margin: with two slots free the
    // first TMMA takes one and the second is refused.
    {
        INFO("tensor gate at spacing 2");
        Pair p;
        p.no_heads();
        p.d.ten_size_q = kTensorFifoDepth - kOccMarginFree;
        const SpacingResult r = run_spacing(p, tmma(0), tmma(0), 2);
        CHECK(r.popped == false);
        CHECK(r.diag == ISO_UNIT_BUSY_TENSOR);
    }
    // NEGATIVE CONTROL: one more slot free and the second op fits on schedule.
    // This is what proves record A costs exactly ONE slot rather than refusing
    // on sight.
    {
        INFO("tensor gate negative control at spacing 2");
        Pair p;
        p.no_heads();
        p.d.ten_size_q = kTensorFifoDepth - (kOccMarginFree + 1);
        const SpacingResult r = run_spacing(p, tmma(0), tmma(0), 2);
        CHECK(r.popped);
        CHECK(r.diag == ISO_ISSUED);
    }
    // AT SPACING 1 the producer is record B — the concurrent take the margin
    // already reserves for — so no slot is charged twice: with two slots free
    // BOTH TMMAs issue and fill the FIFO exactly to its cap, never past it. A
    // margin of two entries would refuse one of them here.
    {
        INFO("tensor gate at spacing 1");
        Pair p;
        p.no_heads();
        p.d.ten_size_q = kTensorFifoDepth - kOccMarginFree;
        const SpacingResult r = run_spacing(p, tmma(0), tmma(0), 1);
        CHECK(r.popped);
        CHECK(r.diag == ISO_ISSUED);
    }
}

TEST_CASE("WarpScheduler: the copy-FIFO gate counts both in-flight records",
          "[rtl][warp_scheduler]") {
    // The copy path's gate carries the same one-entry margin for the unseen
    // concurrent take, so the depths pair off the same way: the boundary is
    // "refused with one slot free, admitted with two", the spacing-2 producer
    // costs a further slot as record A, and the spacing-1 producer is the take
    // the margin already reserves for.
    for (int free_slots = 0; free_slots <= 3; free_slots++) {
        INFO("copy gate with " << free_slots << " slots free");
        Pair p;
        p.d.cp_size_q = kCopyFifoDepth - free_slots;
        CHECK(issue_alone(p, 0, cpasync()) == (free_slots >= kOccMarginFree));
    }
    {
        INFO("copy gate at spacing 2");
        Pair p;
        p.no_heads();
        p.d.cp_size_q = kCopyFifoDepth - kOccMarginFree;
        const SpacingResult r = run_spacing(p, cpasync(), cpasync(), 2);
        CHECK(r.popped == false);
        CHECK(r.diag == ISO_UNIT_BUSY_COPY);
    }
    {
        INFO("copy gate negative control at spacing 2");
        Pair p;
        p.no_heads();
        p.d.cp_size_q = kCopyFifoDepth - (kOccMarginFree + 1);
        const SpacingResult r = run_spacing(p, cpasync(), cpasync(), 2);
        CHECK(r.popped);
        CHECK(r.diag == ISO_ISSUED);
    }
    {
        INFO("copy gate at spacing 1");
        Pair p;
        p.no_heads();
        p.d.cp_size_q = kCopyFifoDepth - kOccMarginFree;
        const SpacingResult r = run_spacing(p, cpasync(), cpasync(), 1);
        CHECK(r.popped);
        CHECK(r.diag == ISO_ISSUED);
    }
}

TEST_CASE("WarpScheduler: the global addr-gen FIFO gate counts the in-transit op",
          "[rtl][warp_scheduler]") {
    // §4.3's LDST FIFO gate: future occupancy is the FIFO's committed depth
    // plus the ops issued but not yet pushed, and an issue that would overflow
    // is refused. The bypass of that in-transit term at spacings 1 and 2 is NOT
    // independently observable — the addr-gen countdown refuses every
    // LDST-unit candidate at those spacings regardless, with the same
    // diagnostic — so this arm sits at spacing 4, the first evaluation the
    // countdown permits, where the in-transit term is the only thing that can
    // refuse. (The joint pair is covered by the countdown arms above, and the
    // overlap is in the conservative direction, so nothing is lost.)

    // THE MARGIN BOUNDARY on this path, swept from both sides: the gate is
    // resolved a rank early and blind to the concurrent decision, so it
    // demands room for the candidate plus one unseen take. A lone store is
    // refused with one slot left and issues from two on.
    for (int free_slots = 0; free_slots <= 3; free_slots++) {
        INFO("addr-gen gate with " << free_slots << " slots free");
        Pair p;
        p.d.st_fifo_count_q = kLdstFifoEntries - free_slots;
        CHECK(issue_alone(p, 0, gstore()) == (free_slots >= kOccMarginFree));
    }
    {
        // Two slots left: the first store takes one and the in-transit term
        // charges it against the second, which is refused on top of the
        // margin.
        Pair p;
        p.no_heads();
        p.d.st_fifo_count_q = kLdstFifoEntries - kOccMarginFree;
        const SpacingResult r = run_spacing(p, gstore(), gstore(), kSpacingLdst);
        CHECK(r.popped == false);
        CHECK(r.diag == ISO_UNIT_BUSY_LDST);
    }
    {
        // NEGATIVE CONTROL: one more slot free and the second op fits. This is
        // what proves the in-transit op costs exactly ONE slot rather than
        // refusing on sight.
        Pair p;
        p.no_heads();
        p.d.st_fifo_count_q = kLdstFifoEntries - (kOccMarginFree + 1);
        const SpacingResult r = run_spacing(p, gstore(), gstore(), kSpacingLdst);
        CHECK(r.popped);
        CHECK(r.diag == ISO_ISSUED);
    }
}

TEST_CASE("WarpScheduler: the scratchpad gate bounds the shared ops the unit has not finished",
          "[rtl][warp_scheduler]") {
    // The scratchpad path's occupancy is accounted against the unit's
    // COMPLETION total, not a push total (§4.3's SHLD paragraph names exactly
    // that pair: a monotonic count of every SHLD/SHST issued against the unit's
    // registered monotonic completion count). A completion happens strictly
    // AFTER the FIFO pop, so the ops the scheduler has issued and the unit has
    // not completed already cover everything sitting in the FIFO — which is
    // why the committed `sm_fifo_size_q` is not summed on top of it, and why
    // the cap is exactly the number of unfinished shared ops.
    Pair p;
    p.no_heads();
    p.d.sm_fifo_size_q = 0;
    p.d.sm_completions_q = 0;
    p.feed(0, {shst(), shst(), shst(), shst(), shst(), shst()});
    p.prime();
    int issues = 0;
    for (int c = 0; c < 8 * kSpacingLdst; c++) {
        p.cycle();
        if (p.popped()) issues++;
    }
    // The gate is resolved a rank early and blind to the decision taken beside
    // it, so it demands room for the candidate plus one unseen concurrent
    // take: the stream binds with the LAST slot still free, one op short of
    // the cap. This count is the margin boundary in this arm's terms, written
    // as the contract's own arithmetic — the stream runs while the unfinished
    // total leaves `kOccMarginFree` entries, so it is exactly one op shorter
    // than the cap.
    CHECK(issues == kSmemFifoDepth - kOccMarginFree + 1);
    DIAG_EXPECT(p, 0, ISO_UNIT_BUSY_LDST);

    // One completion frees exactly one slot: one further op issues and the
    // next does not. The release is honored one ELIG rank late, like every
    // other producer-driven release, so the arm allows the cadence to carry
    // it.
    p.d.sm_completions_q = 1;
    issues = 0;
    for (int c = 0; c < 4 * kSpacingLdst; c++) {
        p.cycle();
        if (p.popped()) issues++;
    }
    CHECK(issues == 1);
    DIAG_EXPECT(p, 0, ISO_UNIT_BUSY_LDST);

    // A second completion admits exactly one more. The margin is a CONSTANT
    // one entry of headroom that travels with the gate, not a reservation that
    // grows as the path fills: each freed slot buys exactly one issue.
    p.d.sm_completions_q = 2;
    issues = 0;
    for (int c = 0; c < 4 * kSpacingLdst; c++) {
        p.cycle();
        if (p.popped()) issues++;
    }
    CHECK(issues == 1);
    DIAG_EXPECT(p, 0, ISO_UNIT_BUSY_LDST);
}

TEST_CASE("WarpScheduler: an in-flight MULTIPLY refuses a SHLD one cycle behind it",
          "[rtl][warp_scheduler]") {
    // THE ONE COLLIDING PAIR AT THE SHIPPED OFFSET SET. MULTIPLY 15 against
    // SHLD 14: a shared load evaluated ONE cycle after a multiply names the
    // same absolute writeback cycle (M+15 = (M+1)+14), and no pair of §4.7
    // offsets differs by two at all — so the +1 depth is the whole of the
    // bitmap's bypass obligation and the +2 depth must never refuse.
    {
        Pair p;
        p.no_heads();
        const SpacingResult r =
            run_spacing(p, unit_op(Unit::kMultiply, 5), shld(8), 1);
        CHECK(r.popped == false);
        CHECK(r.diag == ISO_UNIT_BUSY_LDST);
    }
    {
        // NEGATIVE CONTROL at spacing 2: (M+2)+14 = M+16, which the multiply
        // does not own. The ELIG-rank depth must compare against `offset + 2`;
        // one written with the SELECT rank's `offset + 1` form would see
        // 15 == 15 and refuse here.
        Pair p;
        p.no_heads();
        const SpacingResult r =
            run_spacing(p, unit_op(Unit::kMultiply, 5), shld(8), 2);
        CHECK(r.popped);
        CHECK(r.diag == ISO_ISSUED);
    }
    {
        // NEGATIVE CONTROL on the other side: an ALU op at spacing 1 aims at
        // (M+1)+8 = M+9, nowhere near the multiply's M+15.
        Pair p;
        p.no_heads();
        const SpacingResult r =
            run_spacing(p, unit_op(Unit::kMultiply, 5), alu(9), 1);
        CHECK(r.popped);
        CHECK(r.diag == ISO_ISSUED);
    }
}

TEST_CASE("WarpScheduler: the in-flight decision is visible to the very next scan (RAW/WAW)",
          "[rtl][warp_scheduler]") {
    // THE BYPASS, on the gate that needs it most, at every depth. A writer
    // evaluated at E is selected at E+1 and does not reach `pending_q` until
    // E+2's edge, so the evaluations at E (its own face's hd1), E+1 and E+2
    // must all see it from an in-flight record instead. Without those terms a
    // dependent instruction one cycle behind its producer would issue straight
    // past the scoreboard, which is the one hazard §8 exists to prevent. The
    // successor here is the very next instruction of the SAME warp — the
    // tightest producer/consumer spacing the machine can present, and the only
    // one the SELECT-rank correction has to carry (a record can only conflict
    // with a candidate of its own warp).
    SECTION("RAW on rs1, at all three depths") {
        Pair p;
        p.no_heads();
        p.head2(0, alu(9), alu_srcs(0, 9, 0));
        p.prime();
        p.cycle();
        REQUIRE(p.popped());                 // the writer
        CHECK(p.pending(0) == 0u);           // not committed yet, by construction
        for (int i = 0; i < 3; i++) {
            p.cycle();
            INFO("blocked evaluation " << i);
            CHECK(p.popped() == false);
            DIAG_EXPECT(p, 0, ISO_SCOREBOARD);
        }
        CHECK(p.pending(0) == (1u << 9));    // committed by now, and still held
    }
    SECTION("RAW on rs2") {
        Pair p;
        p.no_heads();
        p.head2(0, alu(9), alu_srcs(0, 0, 9));
        p.prime();
        p.cycle();
        REQUIRE(p.popped());
        p.cycle();
        CHECK(p.popped() == false);
        DIAG_EXPECT(p, 0, ISO_SCOREBOARD);
    }
    SECTION("WAW on rd") {
        Pair p;
        p.no_heads();
        p.head2(0, alu(9), alu(9));          // a second writer of x9
        p.prime();
        p.cycle();
        REQUIRE(p.popped());
        p.cycle();
        CHECK(p.popped() == false);
        DIAG_EXPECT(p, 0, ISO_SCOREBOARD);
    }
    SECTION("a different register is unaffected") {
        Pair p;
        p.no_heads();
        p.head2(0, alu(9), alu_srcs(10, 8, 7));   // touches neither x9 nor x0
        p.prime();
        p.cycle();
        REQUIRE(p.popped());
        p.cycle();
        CHECK(p.popped());
        DIAG_EXPECT(p, 0, ISO_ISSUED);
    }
    SECTION("a different warp is unaffected") {
        // The bypass is per (warp, register), exactly as the plane it stands
        // in for: warp 1's x9 is not warp 0's.
        Pair p;
        p.no_heads();
        const SpacingResult r = run_spacing(p, alu(9), alu_srcs(0, 9, 9), 1);
        CHECK(r.popped);
        CHECK(r.diag == ISO_ISSUED);
    }
    SECTION("a suppressed set is not bypassed either") {
        // §8's fully-inactive-global-load suppression decides at the same
        // rank the bypass reads, so a set that will not fire must not block
        // the next scan. The load claims x11 but its mask is empty.
        Pair p;
        p.no_heads();
        p.mask[0] = 0;
        p.head2(0, gload(11), alu_srcs(0, 11, 0));
        p.prime();
        p.cycle();
        REQUIRE(p.popped());
        p.mask[0] = 0xFFFFFFFFu;
        p.cycle();
        CHECK(p.popped());
        DIAG_EXPECT(p, 0, ISO_ISSUED);
    }
}

TEST_CASE("WarpScheduler: an in-flight counter increment holds the next cycle's wait",
          "[rtl][warp_scheduler]") {
    // The same bypass on the two counter-driven gates, at every depth. A TMEM
    // writer evaluated at E increments the outstanding-tensor counter at E+2,
    // so the evaluations at E, E+1 and E+2 read a counter that does not yet
    // include it — and §2.5 says the warp waits for every op IT issued.
    SECTION("TWAIT against an in-flight tensor writer, intra-face") {
        Pair p;
        p.no_heads();
        p.head2(0, tmma(0), twait(0));       // full drain, one entry behind
        p.prime();
        p.cycle();
        REQUIRE(p.popped());
        CHECK(p.tensor_cnt(0) == 0);         // not committed yet, by construction
        for (int i = 0; i < 3; i++) {
            p.cycle();
            INFO("held evaluation " << i);
            CHECK(p.popped() == false);
        }
        // The DIAGNOSTIC for the intra-face depth is checked separately (see
        // "an intra-face hold names its own gate"), because the code the DUT
        // reports there differs from the one §4.3's gate order requires.
        // ... and it releases once the orchestrator retires that op — one
        // cycle late, because the decrement frees an ELIG rank rather than a
        // selection.
        p.d.tcomp_valid = 1;
        p.d.tcomp_warp = 0;
        p.cycle();
        p.d.tcomp_valid = 0;
        CHECK(p.tensor_cnt(0) == 0);
        p.cycle();
        CHECK(p.popped() == false);
        p.cycle();
        CHECK(p.popped());
        DIAG_EXPECT(p, 0, ISO_ISSUED);
    }
    SECTION("TWAIT at bypass spacing 2") {
        Pair p;
        p.no_heads();
        const uint64_t e = p.cyc;
        p.one(0, tmma(0));
        p.prime();                    // E
        p.cycle();                    // E+1: the writer is selected
        REQUIRE(p.popped());
        p.one(0, twait(0));           // presented from E+2 on
        p.cycle();                    // E+2: the TWAIT's ELIG — record A is the
                                      //      writer, still in the ACT rank
        p.cycle();                    // E+3: refused
        CHECK(p.cyc == e + 4);
        CHECK(p.popped() == false);
        DIAG_EXPECT(p, 0, ISO_AT_TWAIT);
    }
    SECTION("the threshold counts the in-flight op exactly once") {
        // NEGATIVE CONTROL. With one writer in flight and no committed ones, a
        // `TWAIT 1` is satisfied (counter 1 is not > 1) and must issue. A
        // bypass that added the record twice, or that refused whenever any
        // writer was in flight, fails here and passes every arm above.
        Pair p;
        p.no_heads();
        p.head2(0, tmma(0), twait(1));
        p.prime();
        p.cycle();
        REQUIRE(p.popped());
        p.cycle();
        CHECK(p.popped());
        DIAG_EXPECT(p, 0, ISO_ISSUED);
        CHECK(p.issued() == false);   // TWAIT is issue-consumed
    }
    SECTION("CPWAIT against an in-flight CPASYNC") {
        Pair p;
        p.no_heads();
        p.head2(0, cpasync(), cpwait(0));
        p.prime();
        p.cycle();
        REQUIRE(p.popped());
        CHECK(p.copy_cnt(0) == 0);
        for (int i = 0; i < 3; i++) {
            p.cycle();
            INFO("held evaluation " << i);
            CHECK(p.popped() == false);
        }
    }
    SECTION("CPWAIT at bypass spacing 2") {
        Pair p;
        p.no_heads();
        p.one(0, cpasync());
        p.prime();
        p.cycle();
        REQUIRE(p.popped());
        p.one(0, cpwait(0));
        p.cycle();
        p.cycle();
        CHECK(p.popped() == false);
        DIAG_EXPECT(p, 0, ISO_AT_CPWAIT);
    }
    SECTION("CPWAIT's threshold counts the in-flight op exactly once") {
        Pair p;
        p.no_heads();
        p.head2(0, cpasync(), cpwait(1));
        p.prime();
        p.cycle();
        REQUIRE(p.popped());
        p.cycle();
        CHECK(p.popped());
        DIAG_EXPECT(p, 0, ISO_ISSUED);
    }
    SECTION("a wait for another warp's counter is unaffected") {
        Pair p;
        p.no_heads();
        const SpacingResult r = run_spacing(p, tmma(0), twait(0), 1);
        CHECK(r.popped);
        CHECK(r.diag == ISO_ISSUED);
    }
}

TEST_CASE("WarpScheduler: an intra-face hold names its own gate in the diagnostics",
          "[rtl][warp_scheduler]") {
    // §4.3's gate order is `... scoreboard RAW/WAW -> TWAIT hold -> CPWAIT hold
    // -> the per-unit structural gate ...` and `issue_pkg::issue_outcome_e`
    // names one code per gate class — ISO_SCOREBOARD meaning specifically "its
    // candidate has a RAW/WAW conflict". A TWAIT held by its own
    // outstanding-tensor counter is therefore AT_TWAIT and a CPWAIT held by the
    // copy counter is AT_CPWAIT, whichever bypass depth carried the hold: the
    // depth is an implementation of the gate, not a gate of its own.
    //
    // The same hold one cycle further out (the "at bypass spacing 2" sections
    // above) reports the right code, so only the intra-face depth — the
    // SELECT-rank correction applied to a face's hd1 after its hd0 popped — is
    // at issue. The plane is observability only, but it is compared directly
    // against the sim's `current_diagnostics()` at L2 replay and L3 lockstep,
    // where a misattribution reads as a divergence.
    SECTION("a TWAIT held behind its own warp's tensor writer") {
        Pair p;
        p.no_heads();
        p.head2(0, tmma(0), twait(0));
        p.prime();
        p.cycle();
        REQUIRE(p.popped());
        p.cycle();
        REQUIRE(p.popped() == false);
        DIAG_EXPECT(p, 0, ISO_AT_TWAIT);
    }
    SECTION("a CPWAIT held behind its own warp's CPASYNC") {
        Pair p;
        p.no_heads();
        p.head2(0, cpasync(), cpwait(0));
        p.prime();
        p.cycle();
        REQUIRE(p.popped());
        p.cycle();
        REQUIRE(p.popped() == false);
        DIAG_EXPECT(p, 0, ISO_AT_CPWAIT);
    }
}

TEST_CASE("WarpScheduler: the per-warp LSU budget counts the in-flight op",
          "[rtl][warp_scheduler]") {
    // §4.3/§5.2.1's per-warp gate at the bypass depths. Note what this arm can
    // and cannot isolate: any candidate one or two cycles behind a global op is
    // ALSO refused by the shared addr-gen countdown, so the two terms are bound
    // jointly here and the budget's own isolation lives in the spacing-4 arm
    // below ("the per-warp gather budget refuses a warp's fifth global op").
    // The joint arm is still worth its cycles: with neither bypass the
    // candidate would issue.
    Pair p;
    p.no_heads();
    // Three committed entries first, at the addr-gen cadence, with the FIFO
    // swallowing each so its own occupancy gate stays open. The buffer holds
    // exactly three, so it empties by ISSUING them rather than by the TB
    // withdrawing a face a standing verdict would still select.
    p.feed(0, {gstore(), gstore(), gstore()});
    p.prime();
    uint32_t pushes = 0;
    for (int i = 0; i < 3; i++) {
        p.cycle();
        REQUIRE(p.popped());
        pushes++;
        p.d.st_fifo_pushes_q = pushes;
        p.cycles(kSpacingLdst - 1);
    }
    p.cycles(2);
    REQUIRE(p.lsu_cnt(0) == 3);

    // The fourth op takes the budget's last entry. Its successors at spacings
    // 1 and 2 must be refused with the counter still reading 3.
    p.one(0, gstore());
    p.prime();
    p.cycle();
    REQUIRE(p.popped());
    CHECK(p.lsu_cnt(0) == 3);
    p.one(0, gload(5));
    p.cycle();
    p.cycle();
    CHECK(p.popped() == false);
    p.cycle();
    CHECK(p.popped() == false);
    CHECK(p.lsu_cnt(0) == 4);
}

// ===========================================================================
// Occupancy gates (§4.3), including the wrap of their counters
// ===========================================================================

TEST_CASE("WarpScheduler: the tensor FIFO gate refuses at its cap and reopens",
          "[rtl][warp_scheduler]") {
    // §4.3: future occupancy = committed depth + (issued - pushed), refused
    // when it would overflow tensor_fifo_depth (128 at the default geometry).
    // The gate is resolved a rank early off committed state, blind to the
    // decision taken beside it, so it holds ONE entry of headroom for that
    // unseen take: it reopens on the second freed slot, not the first, and the
    // pair of ops that then issues fills the FIFO exactly to its cap.
    Pair p;
    p.no_heads();
    p.head(0, tmma(0));
    p.d.ten_size_q = kTensorFifoDepth;      // the FIFO is already full
    p.prime();
    p.cycle();
    CHECK(p.popped() == false);
    DIAG_EXPECT(p, 0, ISO_UNIT_BUSY_TENSOR);
    // One slot frees, and that is NOT enough: the gate is resolved a rank
    // early and blind to the decision taken beside it, so it demands room for
    // the candidate plus one unseen concurrent take. The refusal STANDS here
    // rather than clearing a cycle later, which is what separates the margin
    // from the one-rank release staleness below.
    p.d.ten_size_q = kTensorFifoDepth - (kOccMarginFree - 1);
    for (int c = 0; c < 3; c++) {
        INFO("one slot free, cycle " << c);
        p.cycle();
        CHECK(p.popped() == false);
        DIAG_EXPECT(p, 0, ISO_UNIT_BUSY_TENSOR);
    }
    // A second slot frees and the gate reopens. The take frees an ELIG rank,
    // so the issue it permits lands on the following selection — the
    // conservative staleness, in the refuse direction.
    p.d.ten_size_q = kTensorFifoDepth - kOccMarginFree;
    p.cycle();
    CHECK(p.popped() == false);
    p.cycle();
    CHECK(p.popped());
    // The headroom the margin holds is exactly the room one concurrent take
    // needs, so the successor riding on it issues too: the pair fills the two
    // free slots and the FIFO stands at its cap, never past it.
    p.cycle();
    CHECK(p.popped());
    // ... and both count against the gate immediately, so every candidate
    // behind them is refused until the FIFO's push counter catches up.
    for (int c = 0; c < 3; c++) {
        INFO("at the cap, cycle " << c);
        p.cycle();
        CHECK(p.popped() == false);
        DIAG_EXPECT(p, 0, ISO_UNIT_BUSY_TENSOR);
    }
}

TEST_CASE("WarpScheduler: the copy FIFO gate honors the engine's own full flag",
          "[rtl][warp_scheduler]") {
    Pair p;
    p.no_heads();
    p.one(0, cpasync());
    p.d.cp_full_q = 1;
    p.prime();
    p.cycle();
    CHECK(p.popped() == false);
    DIAG_EXPECT(p, 0, ISO_UNIT_BUSY_COPY);
    p.d.cp_full_q = 0;
    p.cycle();
    CHECK(p.popped() == false);   // the producer's release is one rank late
    p.cycle();
    CHECK(p.popped());
    p.settle_act();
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
    p.prime();
    uint32_t pushes = 0;
    int issues = 0;
    // 4-cycle addr-gen cadence x 64 issues = well past the 4-bit counters'
    // wrap (16).
    for (int c = 0; c < kSpacingLdst * 64; c++) {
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
    // it carries its own diagnostic — and evaluated here at spacing 4, the
    // first evaluation the addr-gen countdown permits, so the budget is the
    // only term that can refuse.
    Pair p;
    p.no_heads();
    p.head(0, gload(5));
    p.prime();
    // Four issues at the 4-cycle addr-gen cadence. The addr-gen FIFO swallows
    // each entry immediately (its push counter follows) so the FIFO-occupancy
    // gate stays open and the WARP's own budget is the only thing left to
    // refuse; the arbiter clears each pending bit straight away so the WAW
    // gate does not fire first either.
    uint32_t pushes = 0;
    for (int i = 0; i < kGatherEntries; i++) {
        p.cycle();
        INFO("gather-budget issue " << i);
        REQUIRE(p.popped());
        pushes++;
        p.d.st_fifo_pushes_q = pushes;
        p.d.cmt_valid_q = 1;
        p.d.cmt_warp_q = 0;
        p.d.cmt_dest_q = 5;
        p.cycles(kSpacingLdst - 1);
        p.d.cmt_valid_q = 0;
    }
    CHECK(p.lsu_cnt(0) == kGatherEntries);
    // The fifth is refused for the warp's own reason, on every evaluation past
    // the cadence.
    for (int i = 0; i < 4; i++) {
        p.cycle();
        CHECK(p.popped() == false);
    }
    DIAG_EXPECT(p, 0, ISO_LSU_OUTSTANDING);

    // One entry retires: §8's decrement is registered and the ELIG rank that
    // reads it is one further cycle, so the warp issues two cycles after the
    // retire pulse.
    p.d.eret_valid_q = 1;
    p.d.eret_warp_q = 0;
    p.cycle();
    p.d.eret_valid_q = 0;
    CHECK(p.lsu_cnt(0) == kGatherEntries - 1);
    p.cycle();
    CHECK(p.popped() == false);
    p.cycle();
    CHECK(p.popped());
}

// ===========================================================================
// Scoreboard gates (§4.3, §8)
// ===========================================================================

TEST_CASE("WarpScheduler: RAW on rs1 and rs2, WAW on rd",
          "[rtl][warp_scheduler]") {
    Pair p;
    // Claim x9 by issuing a writer, then offer readers of it. The set lands
    // at the act rank's edge, so the bit stands from the cycle after that.
    REQUIRE(issue_alone(p, 0, alu(9)));
    p.settle_act();
    CHECK(p.pending(0) == (1u << 9));

    // RAW via rs1.
    p.no_heads();
    p.one(0, alu_srcs(0, 9, 0));
    p.prime();
    p.cycle();
    CHECK(p.popped() == false);
    DIAG_EXPECT(p, 0, ISO_SCOREBOARD);

    // RAW via rs2.
    p.no_heads();
    p.one(0, alu_srcs(0, 0, 9));
    p.prime();
    p.cycle();
    CHECK(p.popped() == false);
    DIAG_EXPECT(p, 0, ISO_SCOREBOARD);

    // WAW via rd.
    p.no_heads();
    p.one(0, alu(9));
    p.prime();
    p.cycle();
    CHECK(p.popped() == false);
    DIAG_EXPECT(p, 0, ISO_SCOREBOARD);

    // The arbiter commits the write; §8 makes the clear visible next cycle, the
    // ELIG rank reads it there, and the warp issues on the selection after it.
    p.d.cmt_valid_q = 1;
    p.d.cmt_warp_q = 0;
    p.d.cmt_dest_q = 9;
    p.cycle();
    p.d.cmt_valid_q = 0;
    CHECK(p.pending(0) == 0u);
    p.cycle();
    CHECK(p.popped() == false);
    p.cycle();
    CHECK(p.popped());
}

TEST_CASE("WarpScheduler: one warp's pending bits do not gate another warp",
          "[rtl][warp_scheduler]") {
    Pair p;
    REQUIRE(issue_alone(p, 0, alu(9)));
    p.settle_act();
    p.no_heads();
    p.one(1, alu_srcs(0, 9, 9));
    p.prime();
    p.cycle();
    CHECK(p.popped());
    CHECK(p.issued_warp() == 1u);
}

TEST_CASE("WarpScheduler: a source field reading x0 never blocks",
          "[rtl][warp_scheduler]") {
    // Bit 0 of every warp's pending word is a constant zero (§7/§8), which is
    // what lets the scan read both source fields unconditionally.
    Pair p;
    p.no_heads();
    p.one(3, alu_srcs(0, 0, 0));
    p.prime();
    p.cycle();
    CHECK(p.popped());
}

// ===========================================================================
// TWAIT / CPWAIT counter holds (§2.5, §2.7.3)
// ===========================================================================

TEST_CASE("WarpScheduler: TWAIT holds while the counter exceeds its threshold",
          "[rtl][warp_scheduler]") {
    Pair p;
    // Three tensor writers raise warp 0's counter to 3. They are off-arbiter
    // and reserve nothing, so they issue back to back out of one face.
    p.no_heads();
    p.feed(0, {tmma(0), tmma(0), tmma(0)});
    p.prime();
    p.cycles(3);
    p.settle_act();
    CHECK(p.tensor_cnt(0) == 3);

    // wait_group(1): held while the counter is > 1.
    p.no_heads();
    p.one(0, twait(1));
    p.prime();
    p.cycle();
    CHECK(p.popped() == false);
    DIAG_EXPECT(p, 0, ISO_AT_TWAIT);

    // One completion: counter 2, still held.
    p.d.tcomp_valid = 1;
    p.d.tcomp_warp = 0;
    p.cycle();
    p.d.tcomp_valid = 0;
    CHECK(p.tensor_cnt(0) == 2);
    p.cycle();
    CHECK(p.popped() == false);
    DIAG_EXPECT(p, 0, ISO_AT_TWAIT);

    // A second completion takes it to 1 == the threshold, which releases — on
    // the selection after the ELIG rank that first reads the decremented
    // counter.
    p.d.tcomp_valid = 1;
    p.cycle();
    p.d.tcomp_valid = 0;
    CHECK(p.tensor_cnt(0) == 1);
    p.cycle();
    CHECK(p.popped() == false);
    p.cycle();
    CHECK(p.issued() == false);   // TWAIT is ISSUE-CONSUMED: no dispatch face
    DIAG_EXPECT(p, 0, ISO_ISSUED);
}

TEST_CASE("WarpScheduler: TWAIT imm=0 is the full drain",
          "[rtl][warp_scheduler]") {
    Pair p;
    p.no_heads();
    p.one(0, tmma(0));
    p.prime();
    p.cycle();
    p.settle_act();
    CHECK(p.tensor_cnt(0) == 1);
    p.no_heads();
    p.one(0, twait(0));
    p.prime();
    p.cycle();
    DIAG_EXPECT(p, 0, ISO_AT_TWAIT);
    p.d.tcomp_valid = 1;
    p.d.tcomp_warp = 0;
    p.cycle();
    p.d.tcomp_valid = 0;
    CHECK(p.tensor_cnt(0) == 0);
    p.cycle();
    p.cycle();
    DIAG_EXPECT(p, 0, ISO_ISSUED);
}

TEST_CASE("WarpScheduler: CPWAIT is TWAIT's twin on the copy counter",
          "[rtl][warp_scheduler]") {
    Pair p;
    p.no_heads();
    p.feed(0, {cpasync(), cpasync()});
    p.prime();
    p.cycles(2);
    p.settle_act();
    CHECK(p.copy_cnt(0) == 2);

    p.no_heads();
    p.one(0, cpwait(0));
    p.prime();
    p.cycle();
    DIAG_EXPECT(p, 0, ISO_AT_CPWAIT);
    // The engine's completion pulse is REGISTERED; two of them drain it.
    for (int i = 0; i < 2; i++) {
        p.d.ccomp_valid_q = 1;
        p.d.ccomp_warp_q = 0;
        p.cycle();
        p.d.ccomp_valid_q = 0;
    }
    CHECK(p.copy_cnt(0) == 0);
    p.cycle();
    p.cycle();
    DIAG_EXPECT(p, 0, ISO_ISSUED);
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
    // honest about which field it reads. The shadow is SET at selection and
    // read LIVE by the SELECT rank, so the very next selection — the successor
    // standing behind the branch in the same face — is already refused.
    const uint32_t op_branch = (1u << 8);              // ALU_CLS_BRANCH
    const uint32_t op_jal = (2u << 8) | (1u << 7);     // ALU_CLS_JUMP, taken
    const uint32_t op_jalr = (2u << 8) | (1u << 4);    // ALU_CLS_JUMP, JALR
    const uint32_t op_join = (3u << 8) | (1u << 4);    // ALU_CLS_SPECIAL, JOIN
    const uint32_t ops[4] = {op_branch, op_jal, op_jalr, op_join};

    for (int k = 0; k < 4; k++) {
        Pair p;
        p.no_heads();
        p.head2(4, branch(ops[k]), alu(0));
        p.prime();
        p.cycle();
        REQUIRE(p.popped());

        // The warp is ineligible from the next selection on, whatever it
        // offers — and that next cycle is the branch's own ACT rank, so its
        // bundle is registered onto the issue face at its edge.
        p.cycle();
        CHECK(p.popped() == false);
        DIAG_EXPECT(p, 4, ISO_BRANCH_SHADOW);
        REQUIRE(p.face_valid());
        CHECK(p.bundle_op() == ops[k]);
        p.cycle();
        CHECK(p.popped() == false);
        DIAG_EXPECT(p, 4, ISO_BRANCH_SHADOW);
    }
}

TEST_CASE("WarpScheduler: the ALU's correct-resolve clears the shadow",
          "[rtl][warp_scheduler]") {
    // The clear lands on the cycle it is asserted and the shadow is read LIVE
    // in the SELECT rank, so the warp issues on the very next selection — no
    // extra ELIG rank, because the term the clear frees is not a registered
    // verdict term.
    Pair p;
    p.no_heads();
    p.head2(4, branch(1u << 8), alu(0));
    p.prime();
    p.cycle();
    REQUIRE(p.popped());
    p.cycle();
    DIAG_EXPECT(p, 4, ISO_BRANCH_SHADOW);

    p.d.bs_clear = (1u << 4);
    p.cycle();
    p.d.bs_clear = 0;
    CHECK(p.popped() == false);        // the clear lands at THIS cycle's edge
    p.cycle();
    CHECK(p.popped());
    CHECK(p.issued_warp() == 4u);
}

TEST_CASE("WarpScheduler: fetch's redirect-applied clear arrives WITH the flush",
          "[rtl][warp_scheduler]") {
    // §4.3: on a misprediction the clear is deferred to the cycle fetch
    // applies the redirect, so the scheduler keeps seeing the shadow until
    // then. The two clear paths are peers there.
    //
    // BUT `rdz_clear` NEVER ARRIVES ALONE. It is fetch's redirect-APPLIED
    // pulse, and applying a §4.2 redirect empties the named warp's whole
    // instruction buffer on the same edge — the two are one event. The shadow
    // going free must therefore NOT let the warp issue: the verdict the ELIG
    // rank registered during the resolve cycle describes entries the flush
    // destroyed, and every live term the SELECT rank reads has just gone free.
    // A scheduler that acted on that verdict would issue the warp's own
    // pre-flush head — a DUPLICATE when the redirect went to the fall-through,
    // a WRONG-PATH instruction otherwise.
    Pair p;
    p.no_heads();
    p.head2(2, branch(1u << 8), alu(0));
    p.prime();
    p.cycle();
    REQUIRE(p.popped());
    p.cycle();
    DIAG_EXPECT(p, 2, ISO_BRANCH_SHADOW);

    // The resolve cycle. The buffer's registers still present the doomed
    // entries all through it; the flush lands at its edge, with the clear.
    p.d.rdz_clear = (1u << 2);
    p.cycle();
    p.d.rdz_clear = 0;
    p.feed(2, {});
    CHECK(p.popped() == false);

    // The shadow is clear now and the warp has nothing to issue. The stale
    // verdict must be refused, and refused for the reason the flush made true.
    p.cycle();
    CHECK(p.popped() == false);
    DIAG_EXPECT(p, 2, ISO_BUFFER_EMPTY);

    // Refetched from the redirect target: the warp issues that, and only that.
    p.head2(2, alu(5), alu(6));
    p.cycle();
    CHECK(p.popped() == false);      // its ELIG cycle
    p.cycle();
    CHECK(p.popped());
    CHECK(p.issued_warp() == 2u);
}

// ===========================================================================
// The barrier (§4.9, §5.7)
// ===========================================================================

TEST_CASE("WarpScheduler: arrivals park their warps and the last one releases all",
          "[rtl][warp_scheduler]") {
    Pair p;
    // Each warp issues its BARRIER on its own cycle (one issue per cycle) and
    // parks, with its post-barrier op standing behind it in the same face.
    // Barriers are issue-consumed: no dispatch face, and the arriving warp's
    // own diagnostic is AT_BARRIER.
    p.no_heads();
    for (int w = 0; w < kNumWarps; w++) p.head2(w, barrier(), alu(0));
    p.prime();
    uint64_t last_arrival = 0;
    for (int i = 0; i < kNumWarps; i++) {
        p.cycle();
        REQUIRE(p.popped());
        CHECK(p.issued() == false);
        last_arrival = p.cyc - 1;
    }
    // Every warp has arrived, so the release broadcast fires on the next scan
    // and the parked warps' successors — evaluated long ago, held only by the
    // live park bit — are selectable at once.
    p.cycle();
    CHECK(p.cyc == last_arrival + 2);
    CHECK(p.popped());
    CHECK(p.issued());
}

TEST_CASE("WarpScheduler: a parked warp cannot issue past its barrier",
          "[rtl][warp_scheduler]") {
    Pair p;
    p.no_heads();
    p.head2(0, barrier(), alu(0));
    p.prime();
    p.cycle();
    REQUIRE(p.popped());
    DIAG_EXPECT(p, 0, ISO_AT_BARRIER);
    // Warp 0 now offers post-barrier work; it must stay parked while the other
    // seven warps have not arrived.
    for (int i = 0; i < 6; i++) {
        p.cycle();
        CHECK(p.popped() == false);
        DIAG_EXPECT(p, 0, ISO_AT_BARRIER);
    }
}

TEST_CASE("WarpScheduler: the release waits for the scratchpad store path to drain",
          "[rtl][warp_scheduler]") {
    // §5.7's RTL note: the release must not outrun an arrived warp's SHSTs
    // draining toward the banks. The arrived bitmask alone does not provide
    // it, so the release ANDs a ONE-CYCLE SAMPLE of the unit's quiescence
    // pin: the release fires on the cycle AFTER the path goes quiet, never
    // on the cycle itself (the sample is stale only in the safe direction —
    // a store the pin covers was at the FIFO's head a cycle earlier).
    Pair p;
    p.d.sm_store_path_quiescent_q = 0;
    p.no_heads();
    for (int w = 0; w < kNumWarps; w++) p.head2(w, barrier(), alu(0));
    p.prime();
    for (int i = 0; i < kNumWarps; i++) {
        p.cycle();
        REQUIRE(p.popped());
    }
    // All eight have arrived, but the store path is busy: no release.
    p.cycles(4);
    CHECK(p.popped() == false);
    for (int w = 0; w < kNumWarps; w++) DIAG_EXPECT(p, w, ISO_AT_BARRIER);

    // The path drains. The cycle it does, the sampled pin still reads busy:
    // no release. The cycle after, the sample has caught up and the release
    // fires on that cycle's selection.
    p.d.sm_store_path_quiescent_q = 1;
    p.cycle();
    CHECK(p.popped() == false);
    for (int w = 0; w < kNumWarps; w++) DIAG_EXPECT(p, w, ISO_AT_BARRIER);
    p.cycle();
    CHECK(p.popped());
}

TEST_CASE("WarpScheduler: a retired warp drops out of the release count",
          "[rtl][warp_scheduler]") {
    // §4.9: the release target is the RESIDENT warp count, so a barrier
    // reached only by the still-resident warps still releases.
    Pair p;
    // Seven warps arrive; warp 7 never will.
    p.no_heads();
    for (int w = 0; w < 7; w++) p.head2(w, barrier(), alu(0));
    p.prime();
    for (int i = 0; i < 7; i++) {
        p.cycle();
        REQUIRE(p.popped());
    }
    p.cycles(3);
    CHECK(p.popped() == false);

    // Warp 7 retires (ECALL's deactivation returns on the deact face). The
    // release equality is computed from this stage's own next-state vectors, so
    // the scan that follows the retirement releases.
    p.d.deact_valid_q = 1;
    p.d.deact_warp_q = 7;
    p.cycle();
    p.d.deact_valid_q = 0;
    p.cycle();
    CHECK(p.popped());
}

TEST_CASE("WarpScheduler: a deactivated warp is excluded from eligibility",
          "[rtl][warp_scheduler]") {
    Pair p;
    p.d.deact_valid_q = 1;
    p.d.deact_warp_q = 3;
    p.cycle();
    p.d.deact_valid_q = 0;
    p.no_heads();
    p.one(3, alu(0));
    p.prime();
    p.cycle();
    CHECK(p.popped() == false);
    DIAG_EXPECT(p, 3, ISO_INACTIVE);
}

// ===========================================================================
// The writeback-stall freeze (§4.3, §4.7, §4.9) — the two interactions no
// simulator test covers
// ===========================================================================

TEST_CASE("WarpScheduler: a frozen cycle stops issue and holds the face",
          "[rtl][warp_scheduler]") {
    Pair p;
    p.no_heads();
    p.one(0, alu(6));
    p.prime();
    p.cycle();
    REQUIRE(p.popped());
    // ONE further cycle carries the selection through its ACT rank, and the
    // issue face is registered at that cycle's edge. The same cycle is a second
    // candidate's ELIG rank, so when the freeze arrives its verdict is already
    // registered and only the selection is left to take.
    p.no_heads();
    p.one(1, alu(7));
    p.cycle();
    REQUIRE(p.face_valid());
    const uint32_t held_pc = p.bundle_pc();

    // The freeze arrives with that verdict standing. No rank evaluates,
    // nothing pops, nothing is claimed, and the face holds the instruction
    // already presented — clearing it would lose the issue, which is why the
    // freeze is global.
    p.d.wb_stall_q = 1;
    for (int i = 0; i < 3; i++) {
        p.settle();
        CHECK(p.d.hd_pop == 0u);
        CHECK(p.d.sb_set_en == 0);
        p.advance();
        CHECK(p.face_valid());
        CHECK(p.bundle_pc() == held_pc);
        CHECK(p.bundle_rd() == 6u);
    }
    // The logical clock is frozen too (it counts NON-frozen cycles only).
    const uint32_t lc_frozen = p.d.logical_cycle_q;
    p.cycle();
    CHECK(p.d.logical_cycle_q == lc_frozen);

    // The freeze clears and the held cycle re-evaluates identically: the
    // verdict survived it, so the selection lands on the very first non-frozen
    // cycle.
    p.d.wb_stall_q = 0;
    p.cycle();
    REQUIRE(p.popped());
    CHECK(p.issued_warp() == 1u);
    CHECK(p.d.logical_cycle_q == lc_frozen + 1);
}

TEST_CASE("WarpScheduler: a freeze holds barrier arrival, park and release",
          "[rtl][warp_scheduler]") {
    // §4.9's last bullet: the arrival, park and release logic ride the same
    // gated commit as the rest of the issue stage.
    Pair p;
    // (a) ARRIVAL is frozen: a BARRIER presented on a frozen cycle is not
    //     even evaluated, let alone selected, so its warp does not park.
    p.no_heads();
    p.head2(0, barrier(), alu(0));
    p.d.wb_stall_q = 1;
    p.cycles(3);
    CHECK(p.d.hd_pop == 0u);
    p.d.wb_stall_q = 0;
    p.cycle();                 // the ELIG rank the freeze denied it
    CHECK(p.popped() == false);
    p.cycle();
    CHECK(p.popped());
    DIAG_EXPECT(p, 0, ISO_AT_BARRIER);  // it parks now, not while frozen

    // (b) PARK survives a freeze: warp 0's post-barrier op stands behind the
    //     barrier while frozen and after it, and stays parked either way.
    p.d.wb_stall_q = 1;
    p.cycles(2);
    p.d.wb_stall_q = 0;
    p.cycle();
    CHECK(p.popped() == false);
    DIAG_EXPECT(p, 0, ISO_AT_BARRIER);

    // (c) RELEASE is frozen: bring the other seven in, then freeze. Nothing
    //     releases until the freeze clears.
    for (int w = 1; w < kNumWarps; w++) p.head2(w, barrier(), alu(0));
    p.prime();
    for (int i = 0; i < 7; i++) {
        p.cycle();
        REQUIRE(p.popped());
    }
    p.d.wb_stall_q = 1;
    p.cycles(3);
    CHECK(p.popped() == false);
    for (int w = 0; w < kNumWarps; w++) DIAG_EXPECT(p, w, ISO_AT_BARRIER);
    p.d.wb_stall_q = 0;
    p.cycle();
    CHECK(p.popped());
}

TEST_CASE("WarpScheduler: counter decrements land on frozen cycles and release their gates",
          "[rtl][warp_scheduler]") {
    // §8: the scoreboard commits UN-GATED — it has no freeze pin at all — so
    // a completion pulse presented on a frozen cycle is consumed exactly once,
    // on that cycle. The increments cannot collide with it because increments
    // happen at issue and issue is what the freeze holds.
    Pair p;
    // Build up all three counters: 2 tensor, 2 copy, 2 LSU entries.
    p.no_heads();
    p.feed(0, {tmma(0), tmma(0)});
    p.prime();
    p.cycles(2);
    p.no_heads();
    p.feed(0, {cpasync(), cpasync()});
    p.prime();
    p.cycles(2);
    p.no_heads();
    p.feed(0, {gstore(), gstore()});
    p.prime();
    p.cycles(1 + kSpacingLdst);
    p.no_heads();
    p.cycles(2);
    CHECK(p.tensor_cnt(0) == 2);
    CHECK(p.copy_cnt(0) == 2);
    CHECK(p.lsu_cnt(0) == 2);

    // Now freeze, and drive every completion family while frozen.
    p.d.wb_stall_q = 1;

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
    // One tensor, one copy, and BOTH LSU edges landed on the frozen cycle.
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

    // The gates the counters drive release on the first non-frozen scan —
    // which for a face the freeze never let the ELIG rank see is the SECOND
    // non-frozen cycle, the first being that evaluation.
    const uint32_t diag_before = p.diag(0);
    p.one(0, twait(0));
    p.cycles(2);
    // Still frozen: no rank ran, so the plane holds its pre-freeze value
    // rather than diagnosing the TWAIT at all.
    CHECK(p.diag(0) == diag_before);
    p.d.wb_stall_q = 0;
    p.cycle();
    p.cycle();
    DIAG_EXPECT(p, 0, ISO_ISSUED);

    p.no_heads();
    p.one(0, cpwait(0));
    p.prime();
    p.cycle();
    DIAG_EXPECT(p, 0, ISO_ISSUED);
}

TEST_CASE("WarpScheduler: the x0-drop edge releases the §4.3 LSU gate",
          "[rtl][warp_scheduler]") {
    // §5.2.1's x0 drop is the third LSU decrement edge and the only one with
    // no writeback behind it: a global load to x0 with live lanes runs in full
    // and its gather buffer is released without ever presenting, so the gather
    // RELEASE edge is silent for it. What this pins is the machine-level
    // consequence — the gate the counter drives really does re-open on the
    // drop, and the drop composes with the release edge on one cycle exactly
    // as two entries of one warp ending together requires.
    Pair p;
    p.no_heads();
    p.feed(0, {gstore(), gstore()});
    p.prime();
    p.cycles(1 + kSpacingLdst);
    p.no_heads();
    p.cycles(2);
    REQUIRE(p.lsu_cnt(0) == 2);

    // Both edges on one cycle, for one warp: the counter is a sum of arms, so
    // both land. A DUT that made them exclusive would leave the warp at 1.
    p.d.gdec_valid = 1;
    p.d.gdec_warp = 0;
    p.d.gxd_valid_q = 1;
    p.d.gxd_warp_q = 0;
    p.cycle();
    p.d.gdec_valid = 0;
    p.d.gxd_valid_q = 0;
    CHECK(p.lsu_cnt(0) == 0);

    // And the drop stands on a FROZEN cycle: the gather file carries no
    // freeze pin of any kind, so the drop arrives on the frozen cycle it is
    // presented on and is consumed exactly once — the counter's decrement arms
    // sit outside the freeze even though every issue-side increment is inside
    // it.
    p.no_heads();
    p.feed(0, {gstore()});
    p.prime();
    p.cycles(1 + kSpacingLdst);
    p.no_heads();
    p.cycles(2);
    REQUIRE(p.lsu_cnt(0) == 1);
    p.d.wb_stall_q = 1;
    p.d.gxd_valid_q = 1;
    p.d.gxd_warp_q = 0;
    p.cycle();
    p.d.gxd_valid_q = 0;
    CHECK(p.lsu_cnt(0) == 0);
    p.cycle();
    CHECK(p.lsu_cnt(0) == 0);
    p.d.wb_stall_q = 0;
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
    p.one(0, gload(11));
    p.prime();
    p.cycle();
    REQUIRE(p.popped());
    // The act rank fires the faces: no set, but the LSU count still taken.
    p.settle_act();
    CHECK(p.cap_set_en == false);
    CHECK(p.cap_linc);
    CHECK(p.cap_linc_warp == 0u);
    REQUIRE(p.face_valid());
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
    p.one(1, alu(12));
    p.prime();
    p.cycle();
    p.settle_act();
    CHECK(p.cap_set_en);
    CHECK(p.pending(1) == (1u << 12));

    // ... and so does a zero-mask SHARED load, which is not on the global path.
    Pair q;
    q.no_heads();
    q.mask[2] = 0;
    q.one(2, shld(13));
    q.prime();
    q.cycle();
    q.settle_act();
    CHECK(q.cap_set_en);
    CHECK(q.pending(2) == (1u << 13));
}

TEST_CASE("WarpScheduler: a shared op never counts against the LSU budget",
          "[rtl][warp_scheduler]") {
    // §8: shared-memory ops take the scratchpad FIFO and reach neither the
    // coalescing unit nor the gather file, so they never touch the counter.
    Pair p;
    p.no_heads();
    p.one(0, shst());
    p.prime();
    p.cycle();
    p.settle_act();
    CHECK(p.cap_linc == false);
    CHECK(p.lsu_cnt(0) == 0);
}

// ===========================================================================
// Per-warp side state (§2.5, §2.7.1) and the sidebands
// ===========================================================================

TEST_CASE("WarpScheduler: TMEMBASE latches per warp and the row wraps to 12 bits",
          "[rtl][warp_scheduler]") {
    // §2.2/§2.5: after TMEMBASE b, a TMEM row reference resolves to
    // (b + row_imm) & 0xFFF — wrapped ONCE. The two are driven out of ONE
    // face, back to back, which is the tightest ordering the buffer can offer:
    // the TMEMBASE acts at E+2 and the TMMA behind it at E+3, so the base is
    // committed before the row is formed.
    Pair p;
    p.no_heads();
    p.head2(0, tmembase(0x100), tmma(0x002));
    p.prime();
    p.cycle();
    CHECK(p.issued() == false);   // issue-consumed
    DIAG_EXPECT(p, 0, ISO_ISSUED);
    p.cycle();
    REQUIRE(p.issued());
    p.settle_act();
    CHECK(p.d.tmrow_q == 0x102u);
    CHECK(p.tensor_cnt(0) == 1);

    // The base is per warp: warp 1 never wrote one.
    p.no_heads();
    p.one(1, tmma(0x005));
    p.prime();
    p.cycle();
    REQUIRE(p.issued());
    p.settle_act();
    CHECK(p.d.tmrow_q == 0x005u);

    // And the sum wraps at 12 bits rather than carrying out.
    p.no_heads();
    p.head2(2, tmembase(0xFFF), tmma(0x003));
    p.prime();
    p.cycles(2);
    p.settle_act();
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
    p.one(0, cpasync());
    p.prime();
    p.cycle();
    REQUIRE(p.issued());
    p.settle_act();
    CHECK(p.cap_cinc);
    CHECK(p.cap_set_en == false);   // CPASYNC has no rd (§4.7)
    CHECK(p.cap_linc == false);     // and touches neither memory structure
    REQUIRE(p.face_valid());
    CHECK(p.bundle_unit() == static_cast<uint32_t>(Unit::kCopy));
    CHECK(p.copy_cnt(0) == 1);

    // Per warp: a second warp's descriptor charges its own counter only.
    p.no_heads();
    p.one(1, cpasync());
    p.prime();
    p.cycle();
    REQUIRE(p.issued());
    p.settle_act();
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
    p.one(0, tmemrd(6, 0x004));    // an EVEN row
    p.d.par_conflict = 0x1;        // the even slice is claimed
    p.prime();
    p.cycle();
    CHECK(p.popped() == false);
    DIAG_EXPECT(p, 0, ISO_TMEM_PORT_PARITY);

    // The odd slice being claimed does not touch an even row.
    p.d.par_conflict = 0x2;
    p.cycle();
    CHECK(p.popped());

    // ... and the mirror image for an odd row.
    p.no_heads();
    p.one(1, tmemrd(0, 0x005));
    p.d.par_conflict = 0x2;
    p.prime();
    p.cycle();
    CHECK(p.popped() == false);
    DIAG_EXPECT(p, 1, ISO_TMEM_PORT_PARITY);
    p.d.par_conflict = 0x1;
    p.cycle();
    CHECK(p.popped());
}

TEST_CASE("WarpScheduler: the parity verdict is read LIVE in the selecting cycle",
          "[rtl][warp_scheduler]") {
    // `par_conflict` is the ONE producer term that moves in BOTH directions:
    // the orchestrator's published two-ahead drain parity can claim a slice
    // this stage already judged free. Registering it a rank early would
    // therefore be a CORRECTNESS bug, not a latency one — so it is evaluated
    // live in the SELECT rank, and this arm pins both directions.
    SECTION("a claim asserted during the SELECT cycle still blocks it") {
        Pair p;
        p.no_heads();
        p.head(0, tmemrd(0, 0x004));   // an EVEN row
        p.d.par_conflict = 0;          // free when the candidate is evaluated
        p.prime();
        p.d.par_conflict = 0x1;        // the drain claims the even slice HERE
        p.cycle();
        CHECK(p.popped() == false);
        DIAG_EXPECT(p, 0, ISO_TMEM_PORT_PARITY);
        // The claim lifts and the very next selection takes it — no ELIG-rank
        // penalty, precisely because the term is live.
        p.d.par_conflict = 0x2;
        p.cycle();
        CHECK(p.popped());
    }
    SECTION("a claim lifted by the SELECT cycle does not block it") {
        Pair p;
        p.no_heads();
        p.head(0, tmemrd(0, 0x004));
        p.d.par_conflict = 0x1;        // claimed when the candidate is evaluated
        p.prime();
        p.d.par_conflict = 0x0;        // ... and free by the selecting cycle
        p.cycle();
        CHECK(p.popped());
        DIAG_EXPECT(p, 0, ISO_ISSUED);
    }
}

TEST_CASE("WarpScheduler: a TMEMRD behind its own warp's TMEMBASE resolves against the NEW base",
          "[rtl][warp_scheduler]") {
    // The last term of the depth-2 bypass list, and the one with no diagnostic
    // of its own: §2.2/§2.5 resolve a TMEM row against the base the SAME WARP
    // most recently set, and a TMEMBASE selected at E+1 has not reached the
    // per-warp base register when the TMEMRD standing behind it in the same
    // face is evaluated at E. The parity the §4.3 port gate tests must
    // therefore be formed against hd0's own immediate.
    //
    // Base 1 + immediate 4 = row 5, ODD. Against the committed (zero) base the
    // row would be 4, EVEN — so a stage that skipped this term would answer
    // every arm below backwards, which is what makes the pair of sections a
    // real test rather than a coincidence.
    SECTION("the odd slice is claimed: the resolved ODD row defers") {
        Pair p;
        p.no_heads();
        p.head2(0, tmembase(1), tmemrd(0, 0x004));
        p.d.par_conflict = 0x2;
        p.prime();
        p.cycle();
        REQUIRE(p.popped());               // the TMEMBASE, issue-consumed
        CHECK(p.issued() == false);
        p.cycle();
        CHECK(p.popped() == false);
        DIAG_EXPECT(p, 0, ISO_TMEM_PORT_PARITY);
        // The claim moves to the even slice, which an odd row does not touch.
        p.d.par_conflict = 0x1;
        p.cycle();
        CHECK(p.popped());
    }
    SECTION("the even slice is claimed: the resolved ODD row issues at once") {
        Pair p;
        p.no_heads();
        p.head2(0, tmembase(1), tmemrd(0, 0x004));
        p.d.par_conflict = 0x1;
        p.prime();
        p.cycle();
        REQUIRE(p.popped());
        p.cycle();
        CHECK(p.popped());
        DIAG_EXPECT(p, 0, ISO_ISSUED);
    }
}

TEST_CASE("WarpScheduler: TMEMRD's parity follows the per-warp TMEM base",
          "[rtl][warp_scheduler]") {
    // The resolved row is (base + imm) & 0xFFF, so an odd base flips the
    // parity of an even immediate.
    Pair p;
    p.no_heads();
    p.one(0, tmembase(1));
    p.prime();
    p.cycle();
    p.no_heads();
    // An x0 destination: the read claims no pending bit (§4.7/§8), so the WAW
    // gate cannot fire ahead of the parity gate on the repeat below.
    p.head(0, tmemrd(0, 0x004));   // row 5 — ODD
    p.d.par_conflict = 0x1;        // even claimed: no conflict
    p.prime();
    p.cycle();
    CHECK(p.popped());
    p.d.par_conflict = 0x2;        // odd claimed: conflict
    p.cycle();
    CHECK(p.popped() == false);
    DIAG_EXPECT(p, 0, ISO_TMEM_PORT_PARITY);
}

// ===========================================================================
// The SHLD reserved-writeback gate (§4.3, §4.7)
// ===========================================================================

TEST_CASE("WarpScheduler: a shared load on an empty path reserves its slot and stamps a deadline",
          "[rtl][warp_scheduler]") {
    // §4.3: with the shared path empty the fast-path distance holds, so the
    // load claims the bitmap slot at its §4.7 offset — the fast-path distance
    // plus the one-cycle hold margin, 14 from the ELIG cycle — and is stamped
    // with the DEADLINE OF THAT SAME SLOT in the scheduler's logical
    // (non-frozen) cycle count. The stamp and the bitmap slot are two
    // descriptions of one cycle, so the derivation is forced:
    //
    //   the reserved slot is the absolute cycle ELIG + 14;
    //   the logical clock advances once per non-frozen cycle;
    //   so the slot's logical index is the ELIG cycle's index + 14.
    //
    // Naming a cycle by the counter value at its END (the convention that makes
    // the deadline the value a holder compares `lc_now` against) the ELIG
    // cycle's index is the value visible during it plus one — which is how the
    // arm reads it below.
    Pair p;
    p.no_heads();
    p.one(0, shld(8));
    p.settle();
    const uint32_t lc_elig = p.d.logical_cycle_q + 1;
    p.advance();
    CHECK(p.popped() == false);
    p.cycle();
    REQUIRE(p.popped());
    p.settle_act();
    REQUIRE(p.d.swb_valid_q);
    CHECK(p.d.swb_deadline_q == lc_elig + kOffShld);
}

TEST_CASE("WarpScheduler: a store on the shared path takes no reservation",
          "[rtl][warp_scheduler]") {
    Pair p;
    p.no_heads();
    p.one(0, shst());
    p.prime();
    p.cycle();
    REQUIRE(p.popped());
    CHECK(p.d.swb_valid_q == 0);
}

TEST_CASE("WarpScheduler: a reservable shared load whose slot is claimed is DEFERRED",
          "[rtl][warp_scheduler]") {
    // §4.3: a deferral costs one warp one issue slot; issuing unreserved onto
    // a claimed slot would freeze the whole machine for a cycle. The collision
    // is arranged with a MULTIPLY (offset 15) evaluated one cycle before the
    // shared load (offset 14), which is the pair that names the same absolute
    // writeback cycle — and the multiply's reservation has not been written
    // yet, so this refusal is the SELECT-rank correction doing its job.
    Pair p;
    p.no_heads();
    const uint64_t m = p.cyc;
    p.one(0, unit_op(Unit::kMultiply, 5));
    p.prime();                       // M
    p.one(1, shld(8));               // presented from M+1 on
    p.cycle();                       // M+1: the multiply is selected
    REQUIRE(p.popped());
    CHECK(p.issued_warp() == 0u);
    p.cycle();                       // M+2: the shared load is refused
    CHECK(p.popped() == false);
    DIAG_EXPECT(p, 1, ISO_UNIT_BUSY_LDST);

    // One cycle later it aims at the next slot, which is free.
    p.cycle();
    REQUIRE(p.popped());
    CHECK(p.issued_warp() == 1u);
    p.settle_act();
    CHECK(p.d.swb_valid_q == 1);
}

TEST_CASE("WarpScheduler: an occupied unpredictable shared path issues unreserved",
          "[rtl][warp_scheduler]") {
    // A shared STORE in flight makes the path's timing unpredictable
    // (§4.3's predictor invalidation), so the next shared load issues WITHOUT
    // a reservation rather than being deferred.
    Pair p;
    p.no_heads();
    p.one(0, shst());
    p.prime();
    p.cycle();
    REQUIRE(p.popped());
    // The store is in flight: issued 1, completions 0.
    p.one(1, shld(8));
    p.cycles(kSpacingLdst);   // wait out the addr-gen cadence
    REQUIRE(p.popped());
    CHECK(p.d.swb_valid_q == 0);
}

// ===========================================================================
// The fault arms (§4.8.1, §4.8.3) and the panic inhibit
// ===========================================================================

TEST_CASE("WarpScheduler: EBREAK registers a fault at issue and dispatches nothing",
          "[rtl][warp_scheduler]") {
    Pair p;
    p.no_heads();
    p.one(5, ebreak());
    p.prime();
    p.cycle();
    CHECK(p.issued() == false);       // issue-consumed
    DIAG_EXPECT(p, 5, ISO_ISSUED);
    p.settle_act();
    REQUIRE(p.d.pf_valid_q);
    CHECK(p.d.pf_warp_q == 5);
    CHECK(p.d.pf_cause_q == 0x0);     // the r31 cause is the controller's read
    CHECK(p.face_valid() == false);   // nothing dispatched
    // The registration is a one-cycle pulse.
    p.cycle();
    CHECK(p.d.pf_valid_q == 0);
}

TEST_CASE("WarpScheduler: an INVALID decode registers cause 0x2",
          "[rtl][warp_scheduler]") {
    Pair p;
    p.no_heads();
    p.one(2, invalid());
    p.prime();
    p.cycle();
    CHECK(p.issued() == false);
    p.settle_act();
    REQUIRE(p.d.pf_valid_q);
    CHECK(p.d.pf_warp_q == 2);
    CHECK(p.d.pf_cause_q == 0x2);
}

// ---------------------------------------------------------------------------
// §4.8.3's ONE carve-out: fetch-ahead padding past a terminating ECALL
//
// "The one INVALID that does not panic is fetch-ahead padding past a
// terminating ECALL: such a word is off the committed path (its warp was
// marked inactive at the ECALL's issue), so the scheduler retires it silently
// rather than executing it."  The carve-out is stated against the ECALL's
// ISSUE, while §6.5 writes residency at the ECALL's DISPATCH — so for the
// whole issue -> dispatch -> residency latency the warp is architecturally
// retired and still eligible, fetch keeps supplying it, and the padding really
// does get selected. Eligibility therefore CANNOT be what withholds the panic:
// the arms below pin an issue that happens and a fault that does not.
//
// The arms are written at BOTH head depths, because the padding reaches issue
// by two different paths: as the second entry of the ECALL's own face (the
// back-to-back hd1 path) and as a fresh head fetched behind it (hd0). Each has
// its negative control — the same INVALID on a warp that has not ECALLed must
// still register cause 0x2 — because a suppression that fired one warp too
// wide would silence a real illegal instruction and pass every arm that only
// checked the padding.
// ---------------------------------------------------------------------------

TEST_CASE("WarpScheduler: padding behind a terminating ECALL issues and raises no fault",
          "[rtl][warp_scheduler]") {
    // hd1 DEPTH. The ECALL and the padding are the two entries of one face, so
    // the padding is selected on the very next cycle — the earliest an INVALID
    // can possibly follow an ECALL, and the cycle on which the ECALL's own ACT
    // rank runs.
    Pair p;
    p.no_heads();
    p.head2(4, ecall(), invalid());
    p.prime();                          // ELIG
    p.cycle();                          // SELECT: the ECALL
    REQUIRE(p.popped());
    CHECK(p.issued_warp() == 4u);
    CHECK(p.issued());                  // ECALL DISPATCHES (§6.5), it is not
                                        // issue-consumed

    p.cycle();                          // SELECT: the padding / ACT: the ECALL
    REQUIRE(p.popped());                // the padding IS issued...
    CHECK(p.issued_warp() == 4u);
    DIAG_EXPECT(p, 4, ISO_ISSUED);     // ...and reports as issued, not gated
    CHECK(p.issued() == false);         // INVALID is issue-consumed (§4.8.1)
    CHECK(p.d.pf_valid_q == 0);         // the ECALL's own ACT faults nothing

    p.cycle();                          // ACT: the padding
    CHECK(p.d.pf_valid_q == 0);         // ... and registers no cause 0x2
    p.cycles(4);
    CHECK(p.d.pf_valid_q == 0);         // nor late, on any following cycle

    // NEGATIVE CONTROL, same DUT state: a warp that never ECALLed still faults.
    // The suppression is per warp, keyed on that warp's own retirement.
    p.no_heads();
    p.one(1, invalid());
    p.prime();
    p.cycle();
    REQUIRE(p.popped());
    CHECK(p.issued_warp() == 1u);
    p.settle_act();
    REQUIRE(p.d.pf_valid_q);
    CHECK(p.d.pf_warp_q == 1);
    CHECK(p.d.pf_cause_q == 0x2);
}

TEST_CASE("WarpScheduler: padding fetched behind a terminating ECALL raises no fault",
          "[rtl][warp_scheduler]") {
    // hd0 DEPTH. The ECALL empties the buffer and the padding arrives as a
    // fresh head one cycle later — the real front end's shape, since fetch is
    // still running for a warp whose residency bit has not fallen yet (§6.5).
    Pair p;
    p.no_heads();
    p.one(6, ecall());
    p.prime();
    p.cycle();                          // SELECT: the ECALL
    REQUIRE(p.popped());
    CHECK(p.issued_warp() == 6u);

    p.one(6, invalid());                // fetch delivers the padding
    p.cycle();                          // ELIG of the padding as hd0; the pair
                                        // select still reads hd1's verdict
                                        // (this warp popped), which was empty
    CHECK(p.popped() == false);
    p.cycle();                          // SELECT: the padding
    REQUIRE(p.popped());
    CHECK(p.issued_warp() == 6u);
    p.cycle();                          // ACT: the padding
    CHECK(p.d.pf_valid_q == 0);
    p.cycles(4);
    CHECK(p.d.pf_valid_q == 0);

    // NEGATIVE CONTROL at the same depth, on a warp that has not ECALLed.
    p.no_heads();
    p.one(7, invalid());
    p.prime();
    p.cycle();
    REQUIRE(p.popped());
    p.settle_act();
    REQUIRE(p.d.pf_valid_q);
    CHECK(p.d.pf_warp_q == 7);
    CHECK(p.d.pf_cause_q == 0x2);
}

TEST_CASE("WarpScheduler: the ECALL carve-out survives a writeback-stall freeze",
          "[rtl][warp_scheduler]") {
    // §4.3's freeze holds a decision rather than replaying it, so a freeze
    // landing between the ECALL's selection and its ACT rank moves the
    // retirement to the first non-frozen cycle — which is the SAME cycle the
    // padding is selected on. The carve-out must still cover it: a retirement
    // that only took effect the cycle after an un-frozen ACT would leave
    // exactly this one cycle exposed.
    Pair p;
    p.no_heads();
    p.head2(3, ecall(), invalid());
    p.prime();
    p.cycle();                          // SELECT: the ECALL
    REQUIRE(p.popped());
    CHECK(p.issued_warp() == 3u);

    p.d.wb_stall_q = 1;
    p.cycles(3);                        // nothing evaluates, decides or acts
    CHECK(p.popped() == false);
    CHECK(p.d.pf_valid_q == 0);
    p.d.wb_stall_q = 0;

    p.cycle();                          // SELECT: the padding / ACT: the ECALL
    REQUIRE(p.popped());
    CHECK(p.issued_warp() == 3u);
    p.cycle();                          // ACT: the padding
    CHECK(p.d.pf_valid_q == 0);
    p.cycles(3);
    CHECK(p.d.pf_valid_q == 0);
}

TEST_CASE("WarpScheduler: an EBREAK behind a terminating ECALL still panics",
          "[rtl][warp_scheduler]") {
    // The carve-out is written for fetch-ahead PADDING — a word the front end
    // invented past the end of the program — and names the INVALID decode
    // alone. An EBREAK is a word the program really contains and its cause is
    // architectural (r31, §4.8.3), so §4.8.4's registration rule applies to it
    // unchanged. Pinning it here is what keeps the suppression narrow: a
    // carve-out written against "the warp has retired" rather than against
    // "cause 0x2" would swallow this panic too.
    Pair p;
    p.no_heads();
    p.head2(0, ecall(), ebreak());
    p.prime();
    p.cycle();                          // SELECT: the ECALL
    REQUIRE(p.popped());
    p.cycle();                          // SELECT: the EBREAK
    REQUIRE(p.popped());
    CHECK(p.issued() == false);         // issue-consumed
    p.cycle();                          // ACT: the EBREAK
    REQUIRE(p.d.pf_valid_q);
    CHECK(p.d.pf_warp_q == 0);
    CHECK(p.d.pf_cause_q == 0x0);
}

TEST_CASE("WarpScheduler: a deactivated warp's padding is not even selected",
          "[rtl][warp_scheduler]") {
    // The far side of the window. Once §6.5's deactivation has landed the warp
    // is out of the §4.3 scan entirely, so a padding word behind it is refused
    // at the eligibility gate and no fault can follow from it — the same
    // outcome by a different mechanism, and the boundary the carve-out's own
    // arms stop at.
    Pair p;
    p.no_heads();
    p.d.deact_valid_q = 1;
    p.d.deact_warp_q = 2;
    p.cycle();
    p.d.deact_valid_q = 0;

    p.one(2, invalid());
    p.prime();
    p.cycle();
    CHECK(p.popped() == false);
    DIAG_EXPECT(p, 2, ISO_INACTIVE);
    p.cycles(3);
    CHECK(p.d.pf_valid_q == 0);
}

TEST_CASE("WarpScheduler: a relaunched warp faults on an illegal instruction again",
          "[rtl][warp_scheduler]") {
    // The retirement is cleared by §6.2's launch face together with the
    // residency plane it shadows. Without that clear the carve-out would be a
    // one-way latch and every kernel after the first would run with cause 0x2
    // silently disabled on the warps the previous kernel retired.
    Pair p;
    p.no_heads();
    p.one(5, ecall());
    p.prime();
    p.cycle();                          // SELECT: the ECALL — warp 5 retires
    REQUIRE(p.popped());
    p.cycles(2);

    // §6.2: the launch pulse re-loads residency with the launched set.
    p.d.lch_valid = 1;
    p.d.lch_warps = 0xFF;
    p.cycle();
    p.d.lch_valid = 0;

    p.one(5, invalid());
    p.prime();
    p.cycle();
    REQUIRE(p.popped());
    CHECK(p.issued_warp() == 5u);
    p.settle_act();
    REQUIRE(p.d.pf_valid_q);
    CHECK(p.d.pf_warp_q == 5);
    CHECK(p.d.pf_cause_q == 0x2);
}

TEST_CASE("WarpScheduler: the panic inhibit closes the boundary-cycle commit window",
          "[rtl][warp_scheduler]") {
    // §4.8.1 step 2: no further instruction issues after the registration
    // cycle. The inhibit is a top-of-cycle combinational input; the flush the
    // controller drives on the same cycle is what discards the held face.
    Pair p;
    p.no_heads();
    p.one(5, ebreak());
    p.prime();
    p.cycle();
    p.settle_act();
    REQUIRE(p.d.pf_valid_q);

    // Another warp is ready and EVALUATED, but the inhibit refuses the cycle
    // entirely — ALL THREE ranks: nothing is evaluated, nothing selected and
    // nothing acted on.
    p.no_heads();
    p.one(1, alu(4));
    p.prime();
    p.d.panic_issue_inhibit = 1;
    for (int i = 0; i < 2; i++) {
        p.settle();
        CHECK(p.d.hd_pop == 0u);
        CHECK(p.d.sb_set_en == 0);
        p.advance();
        CHECK(p.popped() == false);
        CHECK(p.pending(1) == 0u);
    }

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
    p.one(0, branch(1u << 8));
    p.prime();
    p.cycle();
    REQUIRE(p.popped());
    p.no_heads();
    p.one(1, barrier());
    p.prime();
    p.cycle();
    REQUIRE(p.popped());
    DIAG_EXPECT(p, 1, ISO_AT_BARRIER);

    // A FLUSH cycle selects nothing and acts on nothing: a decision taken here
    // would pop a buffer entry whose record the same edge clears — losing the
    // instruction rather than discarding it. (The panic controller drives the
    // inhibit alongside the flush, §4.8.1 steps 2-3; this is the half of that
    // contract the module closes itself.)
    p.no_heads();
    p.one(2, alu(0));
    p.prime();
    p.d.fl_flush = 1;
    p.settle();
    CHECK(p.d.hd_pop == 0u);
    CHECK(p.d.sb_set_en == 0);
    p.advance();
    p.d.fl_flush = 0;

    // Both earlier warps are ordinary candidates again — the flush cleared the
    // shadow and the barrier arrival alike — and the registered verdict pairs
    // went with it, so each needs its own fresh evaluation.
    p.no_heads();
    p.one(0, alu(0));
    p.prime();
    p.cycle();
    CHECK(p.popped());
    p.no_heads();
    p.one(1, alu(0));
    p.prime();
    p.cycle();
    CHECK(p.popped());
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
    p.settle_act();
    // warp 1: park at a barrier.
    p.no_heads();
    p.one(1, barrier());
    p.prime();
    p.cycle();
    REQUIRE(p.popped());
    // warp 2: enter a branch shadow.
    p.no_heads();
    p.one(2, branch(1u << 8));
    p.prime();
    p.cycle();
    REQUIRE(p.popped());
    // warp 3: retire.
    p.d.deact_valid_q = 1;
    p.d.deact_warp_q = 3;
    p.cycle();
    p.d.deact_valid_q = 0;
    // warp 4: raise its tensor counter so a TWAIT holds.
    p.no_heads();
    p.one(4, tmma(0));
    p.prime();
    p.cycle();
    REQUIRE(p.popped());
    p.cycles(2);

    p.no_heads();
    p.one(0, alu_srcs(0, 9, 0));   // SCOREBOARD
    p.one(1, alu(0));              // AT_BARRIER
    p.one(2, alu(0));              // BRANCH_SHADOW
    p.one(3, alu(0));              // INACTIVE
    p.one(4, twait(0));            // AT_TWAIT
    // warp 5 offers nothing            -> BUFFER_EMPTY
    p.one(6, alu(0));              // one of these issues, the other loses
    p.one(7, alu(0));
    p.prime();
    p.cycle();
    p.cycle();                     // the port is one cycle behind that decision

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
    p.one(3, ecall());
    p.prime();
    p.cycle();
    REQUIRE(p.issued());
    CHECK(p.issued_warp() == 3u);
    p.settle_act();
    REQUIRE(p.face_valid());
    CHECK(p.bundle_unit() == static_cast<uint32_t>(Unit::kSystem));
    // Nothing is reserved and nothing is claimed for it.
    CHECK(p.pending(3) == 0u);
}

