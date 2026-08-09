// tb_lsu_coalescer — SMOKE coverage for rtl/core/lsu_coalescer.sv, the
// coalescing unit (spec §5.2's leader-election minimum-line-request rule,
// §5.2.1's gather-buffer claim gate, §5.3.3's memoryless cache client face).
// The unit's exploration window is open — it has not seen its fit probe and the
// election cone is the shape most likely to move on a timing round — so per
// rtl/CLAUDE.md § Test-authoring timing this is the mechanical smoke gate:
// directed cases for each contract the module header states outright, plus
// randomized sweeps against a self-contained reference coalescer. SVA, mutation
// arms and the L2/L3 collateral are authored once the unit settles.
//
// THE DUT IS STANDALONE: it instantiates nothing, so this TB stands in for both
// neighbors with models that honor each one's PUBLISHED contract rather than
// the DUT's observed behavior.
//
//   THE ADDRESS FIFO is two show-ahead heads over one ordered stream of
//   entries: a meta head and a beat head, with the producer's invariant that a
//   visible meta head implies its four beats are already queued ahead of any
//   later entry's. The model asserts the consumer side of that invariant too —
//   exactly four beat pops per meta pop, in step — because a unit that popped a
//   fifth beat would silently steal the next entry's operands.
//
//   THE L1 CLIENT FACE is `lsu_l1`'s, from its header: `cmd_stall` is the
//   busy term (plus a randomized idle refusal standing in for the tag array's
//   own `tg_cmd_stall`), acceptance is `cmd_valid_q && !cmd_stall`, and the
//   outcome arrives later as a one-cycle registered `cmd_done_q` pulse whose
//   `cmd_retry_q` means "re-present the SAME command". The attempt window is
//   randomized 2–10 cycles, which is the only property of it this unit can see.
//
//   THE GATHER FILE is a busy vector the harness scripts directly, plus the
//   registered busy the DUT's own claim sets.
//
// THE REFERENCE is §5.2's rule written out longhand — iterate: leader = lowest
// residual lane, line = leader's address / 128, match = every residual lane on
// that line, emit one request, clear the match. It is derived from the spec and
// the sim's `leader_match_mask()`, never from the DUT. Every accepted command
// is checked against the reference's next expected request, and the expectation
// advances ONLY on a non-retry outcome — which is the residual-advance rule
// stated as a test rather than as prose.
//
// WHAT THE PER-CYCLE CHECKER PINS, on every cycle of every scenario:
//   - an accepted command matches the reference request the entry is up to, in
//     line address, lane mask, direction, size, signedness and tag;
//   - the WIDE PINS carry all 32 lanes of the entry's operand vectors — not
//     just the masked ones — and are identical across every request of one
//     warp (the warp-constancy claim that buys the second copy's absence);
//   - no cmd_* data field changes between an acceptance and its outcome;
//   - a load claims its gather buffer exactly once, before its first
//     acceptance, with the residual seed as the expected mask, and never while
//     that warp's buffer is busy; a store and a fully-inactive entry claim
//     nothing at all;
//   - the FIFO is consumed four beats to the meta, in step;
//   - A RETRY DOES NOT RE-ELECT. Every retry outcome in every scenario is
//     followed by a re-presentation on the VERY NEXT CYCLE carrying the
//     IDENTICAL line address and lane mask. That is the whole content of "the
//     presentation registers are deliberately untouched", and it is what makes
//     the retry path cost one cycle where a retire costs three.
//
// THE ELECTION'S CYCLE COUNTS are pinned as equalities in their own directed
// scenarios below: meta pop -> first presentation is +3 (four unload beats
// having already run, then ELECT, then MATCH, then the registered rise), and a
// retired request's successor stands +3 cycles after its outcome while a
// retried one stands +1.
#include "catch.hpp"

#include "Vlsu_coalescer.h"
#include "verilated.h"

#include <array>
#include <cstdint>
#include <deque>
#include <random>
#include <string>
#include <vector>

namespace {

// ---------------------------------------------------------------------------
// Geometry, restated from the DUT's shipped defaults rather than read from it:
// LANES 32, BEAT_LANES 8 (so BEATS 4), WORD_W 32, ADDR_W 32, LINE_BYTES 128
// (so OFF_W 7 and LINE_ADDR_W 25), NUM_WARPS 8 (WARP_W 3), CLIENT_TAG_W 16.
// ---------------------------------------------------------------------------
constexpr uint32_t kLanes = 32;
constexpr uint32_t kBeatLanes = 8;
constexpr uint32_t kBeats = 4;
constexpr uint32_t kNumWarps = 8;
constexpr uint32_t kOffW = 7;
constexpr uint32_t kLineBytes = 1u << kOffW;
constexpr uint32_t kLineAddrMask = (1u << (32 - kOffW)) - 1u;
constexpr int kBeatWords = 16;  // 512 b beat record
constexpr int kOffWords = 7;    // 224 b of packed byte offsets
constexpr int kDataWords = 32;  // 1024 b of packed store words

// One Catch2 assertion per call: a scenario body that checked nothing is then
// visibly different from one that passed.
#define COAL_CHECK(cond, msg)            \
    do {                                 \
        const bool coal_ok = (cond);     \
        if (!coal_ok) {                  \
            FAIL(msg);                   \
        }                                \
        REQUIRE(coal_ok);                \
    } while (0)

std::string hex(uint32_t v) {
    static const char* kDigits = "0123456789abcdef";
    std::string s = "0x";
    for (int i = 7; i >= 0; i--) {
        s += kDigits[(v >> (i * 4)) & 0xFu];
    }
    return s;
}

// ---------------------------------------------------------------------------
// One address-FIFO entry: the meta record plus the warp's two operand vectors.
// ---------------------------------------------------------------------------
struct Entry {
    uint32_t warp = 0;
    uint32_t dest = 0;
    bool is_store = false;
    uint32_t size = 2;
    bool sgn = false;
    uint32_t mask = 0xFFFFFFFFu;
    std::array<uint32_t, kLanes> addr{};
    std::array<uint32_t, kLanes> data{};
};

// One line request: what §5.2's rule says the unit must issue.
struct LineReq {
    uint32_t line = 0;
    uint32_t mask = 0;
};

// THE REFERENCE COALESCER (§5.2, and the sim's `leader_match_mask()`): iterate
// leader election over the residual until it empties. Inactive lanes never
// enter the residual, so their stale addresses generate nothing.
std::vector<LineReq> reference_requests(const Entry& e) {
    std::vector<LineReq> out;
    uint32_t residual = e.mask;
    while (residual != 0) {
        uint32_t leader = 0;
        while (((residual >> leader) & 1u) == 0u) {
            leader++;
        }
        const uint32_t line = e.addr[leader] >> kOffW;
        uint32_t match = 0;
        for (uint32_t i = 0; i < kLanes; i++) {
            if (((residual >> i) & 1u) != 0u && (e.addr[i] >> kOffW) == line) {
                match |= (1u << i);
            }
        }
        out.push_back({line, match});
        residual &= ~match;
    }
    return out;
}

// ---------------------------------------------------------------------------
// Entry builders. Addresses are deliberately spread so a grouping bug shows as
// a WRONG GROUP rather than as a missing one.
// ---------------------------------------------------------------------------
Entry make_entry(uint32_t warp, bool is_store, uint32_t mask) {
    Entry e;
    e.warp = warp % kNumWarps;
    e.dest = 1 + (warp % 30);
    e.is_store = is_store;
    e.size = 2;
    e.sgn = false;
    e.mask = mask;
    for (uint32_t i = 0; i < kLanes; i++) {
        e.addr[i] = 0x1000u + i * 4u;
        e.data[i] = 0xD0000000u ^ (warp << 16) ^ (i * 0x01010101u);
    }
    return e;
}

// All 32 lanes inside one line: exactly one request.
Entry coalesced_entry(uint32_t warp, bool is_store) {
    Entry e = make_entry(warp, is_store, 0xFFFFFFFFu);
    for (uint32_t i = 0; i < kLanes; i++) {
        e.addr[i] = 0x4000u + i * 4u;  // 128 bytes = one line
    }
    return e;
}

// Every lane on its own line: 32 requests, the §5.2 worst case.
Entry scattered_entry(uint32_t warp, bool is_store) {
    Entry e = make_entry(warp, is_store, 0xFFFFFFFFu);
    for (uint32_t i = 0; i < kLanes; i++) {
        e.addr[i] = 0x8000u + i * kLineBytes;
    }
    return e;
}

// Four groups of eight, interleaved so the groups are NOT contiguous lane runs
// — a unit that grouped by lane index instead of by line address fails.
Entry grouped_entry(uint32_t warp, bool is_store) {
    Entry e = make_entry(warp, is_store, 0xFFFFFFFFu);
    for (uint32_t i = 0; i < kLanes; i++) {
        e.addr[i] = 0xC000u + (i % 4u) * kLineBytes + (i / 4u) * 4u;
    }
    return e;
}

// ---------------------------------------------------------------------------
// Bit-field helpers for the packed wide pins.
// ---------------------------------------------------------------------------
uint32_t read_field(const uint32_t* words, uint32_t lsb, uint32_t width) {
    const uint32_t w = lsb / 32u;
    const uint32_t b = lsb % 32u;
    uint64_t v = static_cast<uint64_t>(words[w]) >> b;
    if (b + width > 32u) {
        v |= static_cast<uint64_t>(words[w + 1]) << (32u - b);
    }
    return static_cast<uint32_t>(v & ((1ull << width) - 1ull));
}

// ---------------------------------------------------------------------------
// The address-FIFO model: two show-ahead heads over one ordered entry stream.
// ---------------------------------------------------------------------------
struct BeatRec {
    std::array<uint32_t, kBeatWords> words{};
};

class FifoModel {
public:
    void push(const Entry& e) {
        metas.push_back(e);
        for (uint32_t b = 0; b < kBeats; b++) {
            BeatRec r;
            for (uint32_t j = 0; j < kBeatLanes; j++) {
                const uint32_t lane = b * kBeatLanes + j;
                r.words[j] = e.addr[lane];
                r.words[kBeatLanes + j] = e.data[lane];
            }
            beats.push_back(r);
        }
    }

    bool meta_valid() const { return !metas.empty(); }
    bool beat_valid() const { return !beats.empty(); }
    const Entry& meta_head() const { return metas.front(); }
    const BeatRec& beat_head() const { return beats.front(); }

    // Applied at the edge, with the consumer's step invariant checked: an entry
    // is exactly four beats, so a meta pop must land on a multiple of four.
    void apply(bool bpop, bool mpop, std::string& err) {
        if (bpop) {
            if (beats.empty()) {
                err = "bh_pop asserted with no beat head — ILLEGAL at this port";
                return;
            }
            beats.pop_front();
            beats_popped++;
        }
        if (mpop) {
            if (metas.empty()) {
                err = "mh_pop asserted with no meta head — ILLEGAL at this port";
                return;
            }
            metas.pop_front();
            metas_popped++;
            if (beats_popped != metas_popped * kBeats) {
                err = "an entry was consumed in " +
                      std::to_string(beats_popped - (metas_popped - 1) * kBeats) +
                      " beats, not " + std::to_string(kBeats) +
                      " — the beat and meta streams have slipped";
            }
        }
    }

    void clear() {
        metas.clear();
        beats.clear();
        beats_popped = 0;
        metas_popped = 0;
    }

    std::deque<Entry> metas;
    std::deque<BeatRec> beats;
    uint64_t beats_popped = 0;
    uint64_t metas_popped = 0;
};

// ---------------------------------------------------------------------------
// The L1 client-face stub (lsu_l1's header, restated as a model).
// ---------------------------------------------------------------------------
struct HeldCmd {
    bool is_store = false;
    uint32_t line = 0;
    uint32_t size = 0;
    bool sgn = false;
    uint32_t mask = 0;
    uint32_t tag = 0;
    std::array<uint32_t, kLanes> off{};
    std::array<uint32_t, kLanes> data{};

    bool operator==(const HeldCmd& o) const {
        return is_store == o.is_store && line == o.line && size == o.size &&
               sgn == o.sgn && mask == o.mask && tag == o.tag && off == o.off &&
               data == o.data;
    }
};

struct Knobs {
    int retry_pct = 0;        // chance an outcome is a retry
    int idle_refuse_pct = 0;  // chance an idle cycle refuses (tg_cmd_stall)
    int min_attempt = 2;      // attempt window, in cycles
    int max_attempt = 10;
};

}  // namespace

// ---------------------------------------------------------------------------
// The harness. One cycle is: drive the registered inputs, settle (which
// resolves the DUT's outputs and then the combinational-backward `cmd_stall`
// against them), check, then take the edge and apply the identical transition
// to every model.
// ---------------------------------------------------------------------------
namespace {

class Unit {
public:
    Vlsu_coalescer dut;
    FifoModel fifo;
    std::mt19937 rng;
    Knobs knobs;
    int64_t cycle = 0;
    std::string err;

    // --- gather-file model ---
    uint32_t gb_busy = 0;      // the registered busy vector the DUT reads
    uint32_t forced_busy = 0;  // scripted, released by the scenario
    int claims = 0;

    // --- L1 stub state ---
    bool l1_busy = false;
    bool idle_refuse = false;
    int64_t resolve_at = -1;
    bool done_q = false;
    bool retry_q = false;
    bool pending_retry = false;
    HeldCmd held;
    bool holding = false;

    // --- expectation tracking ---
    std::vector<LineReq> exp;    // the current entry's reference sequence
    size_t exp_idx = 0;          // requests already retired
    const Entry* cur = nullptr;  // the entry those requests belong to
    std::deque<Entry> pending;   // entries pushed but not yet started
    Entry cur_store;             // stable copy of the entry under service
    bool have_cur = false;
    bool saw_claim_for_cur = false;
    bool saw_accept_for_cur = false;
    bool have_pins = false;
    std::array<uint32_t, kLanes> pin_off{};
    std::array<uint32_t, kLanes> pin_data{};
    int entries_done = 0;
    // Counted at push rather than read off `pending`, which a scenario may
    // already have drained into the DUT before it asks for the drain to finish.
    int pushed_count = 0;

    // --- the schedule trace (the pinned cycle numbers) ---------------------
    // Recorded on every cycle of every scenario; the directed cases below turn
    // them into equalities and the sweeps get the retry invariant for free.
    std::vector<int64_t> meta_pop_cycles;
    std::vector<int64_t> valid_rise_cycles;
    std::vector<int64_t> retire_cycles;
    bool prev_valid = false;
    // The retry an outcome has just declared, with the group that must survive
    // it untouched. -1 = no retry awaiting its re-presentation.
    int64_t retry_at = -1;
    uint32_t retry_line = 0;
    uint32_t retry_mask = 0;
    // Forced retries, so a directed scenario can drive the path deterministically
    // instead of waiting for `knobs.retry_pct` to roll it.
    int forced_retries = 0;
    int forced_retries_used = 0;

    explicit Unit(uint32_t seed = 0xC0A15CEDu) : rng(seed) {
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
        dut.clk = 0;
        dut.eval();
        cycle = 0;
    }

    void idle_inputs() {
        dut.mh_valid_q = 0;
        dut.mh_warp_q = 0;
        dut.mh_dest_q = 0;
        dut.mh_is_store_q = 0;
        dut.mh_size_q = 0;
        dut.mh_signed_q = 0;
        dut.mh_mask_q = 0;
        dut.bh_valid_q = 0;
        for (int w = 0; w < kBeatWords; w++) {
            dut.bh_data_q[w] = 0;
        }
        dut.gb_busy_q = 0;
        dut.cmd_stall = 0;
        dut.cmd_done_q = 0;
        dut.cmd_retry_q = 0;
        dut.cmd_reason_q = 0;
    }

    void push(const Entry& e) {
        fifo.push(e);
        pending.push_back(e);
        pushed_count++;
    }

    int pct() { return static_cast<int>(rng() % 100u); }

    // The registered inputs, from the models' committed state.
    void drive() {
        if (fifo.meta_valid()) {
            const Entry& m = fifo.meta_head();
            dut.mh_valid_q = 1;
            dut.mh_warp_q = static_cast<uint8_t>(m.warp);
            dut.mh_dest_q = static_cast<uint8_t>(m.dest);
            dut.mh_is_store_q = m.is_store ? 1 : 0;
            dut.mh_size_q = static_cast<uint8_t>(m.size);
            dut.mh_signed_q = m.sgn ? 1 : 0;
            dut.mh_mask_q = m.mask;
        } else {
            dut.mh_valid_q = 0;
            dut.mh_mask_q = 0;
        }
        if (fifo.beat_valid()) {
            dut.bh_valid_q = 1;
            const BeatRec& b = fifo.beat_head();
            for (int w = 0; w < kBeatWords; w++) {
                dut.bh_data_q[w] = b.words[static_cast<size_t>(w)];
            }
        } else {
            dut.bh_valid_q = 0;
        }
        dut.gb_busy_q = static_cast<uint8_t>((gb_busy | forced_busy) & 0xFFu);
        dut.cmd_done_q = done_q ? 1 : 0;
        dut.cmd_retry_q = retry_q ? 1 : 0;
        dut.cmd_reason_q = static_cast<uint8_t>(retry_q ? 1 : 0);
    }

    // Resolve the DUT's outputs, then the one combinational-backward wire.
    void settle() {
        dut.clk = 0;
        dut.eval();
        idle_refuse = !l1_busy && (pct() < knobs.idle_refuse_pct);
        dut.cmd_stall = (l1_busy || idle_refuse) ? 1 : 0;
        dut.eval();
    }

    bool accepted() const { return dut.cmd_valid_q != 0 && dut.cmd_stall == 0; }

    HeldCmd sample_cmd() {
        HeldCmd c;
        c.is_store = dut.cmd_is_store_q != 0;
        c.line = dut.cmd_line_addr_q;
        c.size = dut.cmd_size_q;
        c.sgn = dut.cmd_signed_q != 0;
        c.mask = dut.cmd_mask_q;
        c.tag = dut.cmd_tag_q;
        for (uint32_t i = 0; i < kLanes; i++) {
            c.off[i] = read_field(&dut.cmd_off_q[0], i * kOffW, kOffW);
            c.data[i] = dut.cmd_data_q[i];
        }
        return c;
    }

    void fail(const std::string& m) {
        if (err.empty()) {
            err = m + " @cycle " + std::to_string(cycle);
        }
    }

    // --- the per-cycle checker, run after settle() -------------------------
    void check() {
        // THE RETRY CONTRACT, checked wherever a retry happens rather than in
        // one scenario: a retry re-raises valid on the very next cycle with the
        // presentation registers as they stood. A DUT that re-ran the election
        // on a retry would land a cycle late, a different mask, or both.
        const bool valid_now = dut.cmd_valid_q != 0;
        if (valid_now && !prev_valid) {
            if (retry_at >= 0) {
                if (cycle != retry_at + 1) {
                    fail("a retried command re-presented " +
                         std::to_string(cycle - retry_at) +
                         " cycles after its outcome, want 1 — a retry must not "
                         "walk the election again");
                    return;
                }
                if (dut.cmd_line_addr_q != retry_line ||
                    dut.cmd_mask_q != retry_mask) {
                    fail("a retried command re-presented with line " +
                         hex(dut.cmd_line_addr_q) + " / mask " +
                         hex(dut.cmd_mask_q) + ", want the untouched " +
                         hex(retry_line) + " / " + hex(retry_mask) +
                         " — the retry RE-ELECTED");
                    return;
                }
                retry_at = -1;
            }
            valid_rise_cycles.push_back(cycle);
        }
        prev_valid = valid_now;
        if (dut.cmd_done_q != 0) {
            if (dut.cmd_retry_q != 0) {
                retry_at = cycle;
                retry_line = dut.cmd_line_addr_q;
                retry_mask = dut.cmd_mask_q;
            } else {
                retire_cycles.push_back(cycle);
            }
        }

        // A claim pulse: at most one per load entry, before its first
        // acceptance, with the residual seed as the expected mask, and never
        // while that warp's buffer is busy.
        if (dut.gcl_valid_q != 0) {
            claims++;
            if (!have_cur) {
                fail("a gather claim was pulsed with no entry under service");
                return;
            }
            if (cur_store.is_store) {
                fail("a STORE claimed a gather buffer (§5.2: stores use none)");
                return;
            }
            if (cur_store.mask == 0) {
                fail("a fully-inactive entry claimed a gather buffer");
                return;
            }
            if (saw_claim_for_cur) {
                fail("a second gather claim for one entry");
                return;
            }
            if (saw_accept_for_cur) {
                fail("the gather claim trailed the entry's first line request "
                     "— the buffer must be armed before data can arrive");
                return;
            }
            if (((gb_busy | forced_busy) >> cur_store.warp & 1u) != 0u) {
                fail("a gather claim was pulsed while that warp's buffer was "
                     "busy (§5.2.1's structural hazard)");
                return;
            }
            if (dut.gcl_warp_q != cur_store.warp) {
                fail("gcl_warp_q was " + std::to_string(dut.gcl_warp_q) +
                     ", want " + std::to_string(cur_store.warp));
                return;
            }
            if (dut.gcl_dest_q != cur_store.dest) {
                fail("gcl_dest_q was " + std::to_string(dut.gcl_dest_q) +
                     ", want " + std::to_string(cur_store.dest));
                return;
            }
            if (dut.gcl_mask_q != cur_store.mask) {
                fail("gcl_mask_q was " + hex(dut.gcl_mask_q) +
                     ", want the residual seed " + hex(cur_store.mask));
                return;
            }
            saw_claim_for_cur = true;
        }

        // The wide pins are warp-constant: once an entry is under service they
        // carry ALL 32 of its lanes and never move between its requests.
        if (dut.cmd_valid_q != 0) {
            if (!have_cur) {
                fail("a command stood with no entry under service");
                return;
            }
            const HeldCmd c = sample_cmd();
            for (uint32_t i = 0; i < kLanes; i++) {
                if (c.off[i] != (cur_store.addr[i] & (kLineBytes - 1u))) {
                    fail("cmd_off_q lane " + std::to_string(i) + " was " +
                         hex(c.off[i]) + ", want " +
                         hex(cur_store.addr[i] & (kLineBytes - 1u)));
                    return;
                }
                if (c.data[i] != cur_store.data[i]) {
                    fail("cmd_data_q lane " + std::to_string(i) + " was " +
                         hex(c.data[i]) + ", want " + hex(cur_store.data[i]));
                    return;
                }
            }
            if (have_pins && (c.off != pin_off || c.data != pin_data)) {
                fail("the warp-constant pins moved between two line requests "
                     "of one warp");
                return;
            }
            pin_off = c.off;
            pin_data = c.data;
            have_pins = true;
        }

        // A held attempt may not mutate: nothing the cache still reads from the
        // slot changes between acceptance and outcome.
        if (holding && dut.cmd_valid_q != 0) {
            const HeldCmd c = sample_cmd();
            if (!(c == held)) {
                fail("a cmd_* field changed while the attempt was in flight "
                     "(§5.3.3: the slot is the cache's only copy)");
                return;
            }
        }

        // An acceptance must be the reference's next expected request.
        if (accepted()) {
            const HeldCmd c = sample_cmd();
            if (!have_cur) {
                fail("a command was accepted with no entry under service");
                return;
            }
            if (exp_idx >= exp.size()) {
                fail("a line request was accepted after the entry's residual "
                     "was empty — a duplicate or a phantom group");
                return;
            }
            const LineReq& w = exp[exp_idx];
            if (c.line != (w.line & kLineAddrMask)) {
                fail("cmd_line_addr_q was " + hex(c.line) + ", want " +
                     hex(w.line & kLineAddrMask) + " (request " +
                     std::to_string(exp_idx) + ")");
                return;
            }
            if (c.mask != w.mask) {
                fail("cmd_mask_q was " + hex(c.mask) + ", want the leader's "
                     "match mask " + hex(w.mask) + " (request " +
                     std::to_string(exp_idx) + ")");
                return;
            }
            if (c.is_store != cur_store.is_store || c.size != cur_store.size ||
                c.sgn != cur_store.sgn) {
                fail("the command's direction/size/signedness did not match "
                     "the entry's meta");
                return;
            }
            if (c.tag != (cur_store.warp & 0xFFFFu)) {
                fail("cmd_tag_q was " + hex(c.tag) +
                     ", want the claiming warp id " +
                     std::to_string(cur_store.warp));
                return;
            }
            if (!cur_store.is_store && cur_store.mask != 0 &&
                !saw_claim_for_cur) {
                fail("a LOAD's line request was accepted before its gather "
                     "buffer was claimed (§5.2.1)");
                return;
            }
            saw_accept_for_cur = true;
        }
    }

    // --- the edge ----------------------------------------------------------
    void advance() {
        const bool bpop = dut.bh_pop != 0;
        const bool mpop = dut.mh_pop != 0;
        const bool acc = accepted();
        const HeldCmd sampled = (dut.cmd_valid_q != 0) ? sample_cmd() : HeldCmd{};
        const bool claim = dut.gcl_valid_q != 0;
        const uint32_t claim_warp = dut.gcl_warp_q;

        // An entry starts at ITS meta pop: from that edge the DUT holds it.
        const bool starts = mpop;
        if (mpop) {
            meta_pop_cycles.push_back(cycle);
        }

        dut.clk = 1;
        dut.eval();
        cycle++;

        if (dut.rst_n == 0) {
            return;
        }

        std::string ferr;
        fifo.apply(bpop, mpop, ferr);
        if (!ferr.empty()) {
            fail(ferr);
            return;
        }

        if (starts) {
            if (pending.empty()) {
                fail("the DUT started an entry the harness never pushed");
                return;
            }
            if (have_cur && exp_idx < exp.size()) {
                fail("the DUT pulled a new entry with the previous warp's "
                     "residual still non-empty (§5.2 is blocking per warp)");
                return;
            }
            cur_store = pending.front();
            pending.pop_front();
            cur = &cur_store;
            exp = reference_requests(cur_store);
            exp_idx = 0;
            have_cur = true;
            saw_claim_for_cur = false;
            saw_accept_for_cur = false;
            have_pins = false;
        }

        // The gather file latches a claim on this edge.
        if (claim) {
            gb_busy |= (1u << claim_warp);
        }

        // The L1 stub: accept, then resolve after a randomized window.
        if (acc) {
            held = sampled;
            holding = true;
            l1_busy = true;
            const int span =
                knobs.min_attempt +
                static_cast<int>(rng() % static_cast<uint32_t>(
                                     knobs.max_attempt - knobs.min_attempt + 1));
            resolve_at = cycle - 1 + span;
            if (forced_retries > 0) {
                forced_retries--;
                forced_retries_used++;
                pending_retry = true;
            } else {
                pending_retry = (pct() < knobs.retry_pct);
            }
        }
        done_q = false;
        retry_q = false;
        if (l1_busy && cycle == resolve_at) {
            l1_busy = false;
            holding = false;
            done_q = true;
            retry_q = pending_retry;
            if (!pending_retry) {
                exp_idx++;
                if (have_cur && exp_idx == exp.size()) {
                    entries_done++;
                }
            }
        }
    }

    // One full cycle.
    void step() {
        drive();
        settle();
        check();
        advance();
    }

    // Runs until every pushed entry has been fully serviced, or the cap trips.
    void run_until_drained(int64_t cap, const std::string& label) {
        const int want = pushed_count;
        int64_t t = 0;
        while (t < cap && err.empty()) {
            step();
            t++;
            if (entries_done == want && dut.idle_q != 0 && !fifo.meta_valid()) {
                break;
            }
        }
        COAL_CHECK(err.empty(), label << ": " << err);
        COAL_CHECK(entries_done == want,
                   label << ": only " << entries_done << " of " << want
                         << " entries were serviced in " << t << " cycles");
    }
};

// The gather file releases a warp's buffer once its load completes; the smoke
// harness models "the writeback commits promptly" by clearing the busy bit a
// fixed number of cycles after the entry's last request retires. Scenarios that
// want the hazard force it instead.
void release_all_buffers(Unit& u) { u.gb_busy = 0; }

}  // namespace

// ---------------------------------------------------------------------------
// RESET
// ---------------------------------------------------------------------------
TEST_CASE("lsu_coalescer: reset leaves the unit idle and presenting nothing",
          "[rtl][lsu_coal]") {
    Unit u;
    for (int i = 0; i < 8; i++) {
        u.drive();
        u.settle();
        COAL_CHECK(u.dut.idle_q != 0, "idle_q was low with an empty FIFO");
        COAL_CHECK(u.dut.cmd_valid_q == 0,
                   "a command stood after reset with no entry pushed");
        COAL_CHECK(u.dut.gcl_valid_q == 0, "a gather claim was pulsed at reset");
        COAL_CHECK(u.dut.bh_pop == 0 && u.dut.mh_pop == 0,
                   "the FIFO was popped with no entry pushed");
        u.advance();
    }
}

TEST_CASE("lsu_coalescer: an entry interrupted by reset leaves no residue",
          "[rtl][lsu_coal]") {
    Unit u;
    u.push(grouped_entry(3, false));
    // Let the unload start, then reset mid-entry.
    for (int i = 0; i < 6; i++) {
        u.step();
    }
    u.dut.rst_n = 0;
    for (int i = 0; i < 3; i++) {
        u.idle_inputs();
        u.settle();
        u.advance();
    }
    u.dut.rst_n = 1;
    u.fifo.clear();
    u.pending.clear();
    u.gb_busy = 0;
    u.l1_busy = false;
    u.holding = false;
    u.done_q = false;
    u.retry_q = false;
    u.have_cur = false;
    u.entries_done = 0;
    u.pushed_count = 0;
    u.err.clear();

    u.drive();
    u.settle();
    COAL_CHECK(u.dut.cmd_valid_q == 0, "a command survived reset");
    COAL_CHECK(u.dut.gcl_valid_q == 0, "a gather claim survived reset");
    COAL_CHECK(u.dut.idle_q != 0, "the unit did not return to idle after reset");
    u.advance();

    // And it is usable immediately.
    u.push(coalesced_entry(1, false));
    u.run_until_drained(200, "recovery after reset");
}

// ---------------------------------------------------------------------------
// THE GROUPING RULE (§5.2)
// ---------------------------------------------------------------------------
TEST_CASE("lsu_coalescer: a fully coalesced warp issues exactly one request",
          "[rtl][lsu_coal]") {
    for (bool store : {false, true}) {
        Unit u;
        const Entry e = coalesced_entry(2, store);
        COAL_CHECK(reference_requests(e).size() == 1,
                   "the fixture is not fully coalesced");
        u.push(e);
        u.run_until_drained(200, store ? "coalesced store" : "coalesced load");
        COAL_CHECK(u.claims == (store ? 0 : 1),
                   "claim count was " << u.claims << " for a "
                                      << (store ? "store" : "load"));
    }
}

TEST_CASE("lsu_coalescer: a fully scattered warp issues one request per lane",
          "[rtl][lsu_coal]") {
    Unit u;
    const Entry e = scattered_entry(4, false);
    COAL_CHECK(reference_requests(e).size() == kLanes,
               "the fixture is not fully scattered");
    u.push(e);
    u.run_until_drained(2000, "scattered load");
    // Each request must have carried exactly one lane: the reference already
    // pins that, and the run checked every acceptance against it.
    COAL_CHECK(u.claims == 1, "a scattered load claimed " << u.claims
                                                          << " times");
}

TEST_CASE("lsu_coalescer: partial groups are formed by line, not by lane index",
          "[rtl][lsu_coal]") {
    Unit u;
    const Entry e = grouped_entry(5, false);
    const auto ref = reference_requests(e);
    COAL_CHECK(ref.size() == 4, "the fixture does not form four groups");
    // The groups are strided lane sets, so a unit grouping contiguous lanes
    // would produce four requests with the WRONG masks and fail the checker.
    COAL_CHECK(ref[0].mask == 0x11111111u,
               "the fixture's first group is not the strided set: "
                   << hex(ref[0].mask));
    u.push(e);
    u.run_until_drained(400, "strided groups");
}

// ---------------------------------------------------------------------------
// DIVERGENCE (§2.6 / §5.2's residual seed)
// ---------------------------------------------------------------------------
TEST_CASE("lsu_coalescer: inactive lanes generate nothing", "[rtl][lsu_coal]") {
    Unit u;
    // Half the lanes inactive, and the inactive ones carry addresses on lines
    // NO active lane touches — so a unit that seeded the residual with all
    // lanes would issue extra requests the checker rejects.
    Entry e = make_entry(6, false, 0x0000FFFFu);
    for (uint32_t i = 0; i < kLanes; i++) {
        e.addr[i] = (i < 16) ? (0x2000u + i * 4u)
                             : (0x9000u + i * kLineBytes);  // stale, off-line
    }
    const auto ref = reference_requests(e);
    COAL_CHECK(ref.size() == 1,
               "the fixture's active half is not one line: " << ref.size());
    u.push(e);
    u.run_until_drained(200, "divergent load");
    COAL_CHECK(u.claims == 1, "a divergent load claimed " << u.claims
                                                          << " times");
}

TEST_CASE("lsu_coalescer: a fully inactive entry completes with no request and "
          "no claim", "[rtl][lsu_coal]") {
    Unit u;
    Entry dead = make_entry(7, false, 0x00000000u);
    u.push(dead);
    u.push(coalesced_entry(1, false));  // proves the unit moved on

    int64_t t = 0;
    while (t < 400 && u.err.empty()) {
        u.step();
        t++;
        if (u.entries_done == 1 && u.dut.idle_q != 0 && !u.fifo.meta_valid()) {
            break;
        }
    }
    COAL_CHECK(u.err.empty(), "fully-inactive entry: " << u.err);
    // The dead entry never enters `entries_done` (it has no requests to
    // retire), so what is checked is that it was CONSUMED from the FIFO and the
    // live entry behind it was serviced.
    COAL_CHECK(u.fifo.metas_popped == 2,
               "the fully-inactive entry was not consumed: "
                   << u.fifo.metas_popped << " metas popped");
    COAL_CHECK(u.entries_done == 1,
               "the entry behind the fully-inactive one was not serviced");
    COAL_CHECK(u.claims == 1,
               "claim count was " << u.claims
                                  << " — a fully-inactive entry must claim "
                                     "nothing");
}

// ---------------------------------------------------------------------------
// THE OUTCOME PROTOCOL (§5.3.3)
// ---------------------------------------------------------------------------
TEST_CASE("lsu_coalescer: a retry re-presents the identical group and the "
          "residual does not advance", "[rtl][lsu_coal]") {
    Unit u;
    u.knobs.retry_pct = 45;
    u.push(grouped_entry(2, false));
    u.push(grouped_entry(3, true));
    u.run_until_drained(4000, "retry storm");
    // The checker's expectation advances only on a non-retry outcome, so a unit
    // that dropped a group on a retry, or advanced past one, cannot get here.
}

// ---------------------------------------------------------------------------
// THE ELECTION SCHEDULE, PINNED AS EQUALITIES. §5.2's rule runs over two
// cycles — ELECT registers the leader's line, MATCH registers the group mask —
// so the numbers below are the shape of the datapath, not a bound on it. They
// feed the composed constants in tb/lsu_cluster/ and the realignment table.
// ---------------------------------------------------------------------------
TEST_CASE("lsu_coalescer: the meta pop stands its first line request three "
          "cycles later", "[rtl][lsu_coal]") {
    Unit u;
    // No refusals and no retries: the number under test is the election's, not
    // the cache stub's.
    u.push(grouped_entry(2, false));
    u.run_until_drained(400, "election schedule");

    COAL_CHECK(u.meta_pop_cycles.size() == 1,
               "the entry's meta popped " << u.meta_pop_cycles.size()
                                          << " times, expected once");
    COAL_CHECK(!u.valid_rise_cycles.empty(),
               "the entry never presented a line request");
    const int64_t d = u.valid_rise_cycles[0] - u.meta_pop_cycles[0];
    COAL_CHECK(d == 3,
               "meta pop -> the first presentation measured " << d
                   << " cycles, expected 3: the ELECT cycle, the MATCH cycle, "
                      "and the registered rise");
}

TEST_CASE("lsu_coalescer: a retired request's successor stands three cycles "
          "after the outcome", "[rtl][lsu_coal]") {
    Unit u;
    // A fixed attempt window keeps every outcome on a known cycle; the entry
    // forms four groups, so three retires are each followed by a successor.
    u.knobs.min_attempt = 4;
    u.knobs.max_attempt = 4;
    const Entry e = grouped_entry(3, false);
    COAL_CHECK(reference_requests(e).size() == 4,
               "the fixture does not form four groups");
    u.push(e);
    u.run_until_drained(400, "retire cadence");

    COAL_CHECK(u.retire_cycles.size() == 4,
               "the entry retired " << u.retire_cycles.size()
                                    << " line requests, expected 4");
    COAL_CHECK(u.valid_rise_cycles.size() == 4,
               "the entry presented " << u.valid_rise_cycles.size()
                                      << " times, expected 4 — a re-presentation "
                                         "means something retried");
    for (size_t k = 1; k < u.valid_rise_cycles.size(); k++) {
        const int64_t d = u.valid_rise_cycles[k] - u.retire_cycles[k - 1];
        COAL_CHECK(d == 3,
                   "request " << k << " stood " << d
                              << " cycles after its predecessor's outcome, "
                                 "expected 3: the residual commits on the "
                                 "outcome edge, then ELECT, then MATCH");
    }
}

TEST_CASE("lsu_coalescer: a retry re-presents in one cycle and elects nothing",
          "[rtl][lsu_coal]") {
    Unit u;
    u.knobs.min_attempt = 3;
    u.knobs.max_attempt = 3;
    // The first three attempts retry, so the retry path is walked back to back
    // on one group before it is allowed to retire.
    u.forced_retries = 3;
    u.push(coalesced_entry(4, false));
    u.run_until_drained(400, "forced retry chain");

    COAL_CHECK(u.forced_retries_used == 3,
               "the scenario forced " << u.forced_retries_used
                                      << " retries, expected 3");
    // One elected group, four presentations of it: the checker above already
    // pinned each re-presentation at outcome + 1 with the line and mask
    // unchanged, so what is left to say is that no extra group appeared.
    COAL_CHECK(u.valid_rise_cycles.size() == 4,
               "a group retried three times presented "
                   << u.valid_rise_cycles.size()
                   << " times, expected 4 — one election and three "
                      "re-presentations");
    COAL_CHECK(u.retire_cycles.size() == 1,
               "the retried group retired " << u.retire_cycles.size()
                                            << " times, expected once");
}

TEST_CASE("lsu_coalescer: the slot holds under a refusal before acceptance",
          "[rtl][lsu_coal]") {
    Unit u;
    // The idle refusal is the tag array's `tg_cmd_stall` seen from this side:
    // the command must stand unchanged until the refusal lifts.
    u.knobs.idle_refuse_pct = 60;
    u.push(grouped_entry(1, false));
    u.push(scattered_entry(2, true));
    u.run_until_drained(6000, "pre-acceptance refusal storm");
}

TEST_CASE("lsu_coalescer: no command is accepted twice", "[rtl][lsu_coal]") {
    // The outcome cycle is the one cycle on which the cache's busy has cleared
    // while the producer has not yet seen the outcome; a producer that held
    // valid through it would have its retired command accepted a second time.
    // The reference expectation is bounds-checked, so the duplicate surfaces as
    // "accepted after the residual was empty".
    Unit u;
    u.knobs.min_attempt = 2;
    u.knobs.max_attempt = 2;  // the tightest window: done immediately after
    for (uint32_t w = 0; w < 4; w++) {
        u.push(coalesced_entry(w, (w % 2) == 1));
    }
    u.run_until_drained(1000, "tight-window duplicate check");
}

// ---------------------------------------------------------------------------
// THE CLAIM GATE (§5.2.1)
// ---------------------------------------------------------------------------
TEST_CASE("lsu_coalescer: a load stalls while its warp's gather buffer is busy",
          "[rtl][lsu_coal]") {
    Unit u;
    const uint32_t warp = 5;
    u.forced_busy = (1u << warp);
    u.push(coalesced_entry(warp, false));

    // Under the forced hazard the entry is not touched at all: §5.2.1's gate is
    // tested on the meta head BEFORE the pull, so the entry stays queued (the
    // sim's claim-before-pop), the unit stays parked in idle, and neither head
    // is popped for as long as the buffer is busy.
    for (int i = 0; i < 40; i++) {
        u.step();
        COAL_CHECK(u.err.empty(), "gather-busy stall: " << u.err);
        COAL_CHECK(u.dut.gcl_valid_q == 0,
                   "a claim was pulsed while the buffer was busy @cycle "
                       << u.cycle);
        COAL_CHECK(u.dut.cmd_valid_q == 0,
                   "a line request stood while the claim was blocked @cycle "
                       << u.cycle);
        COAL_CHECK(u.dut.mh_pop == 0,
                   "the blocked entry's meta was popped @cycle " << u.cycle
                       << " — a load must hold its FIFO entry while its "
                          "gather buffer is busy");
        COAL_CHECK(u.dut.bh_pop == 0,
                   "the blocked entry's beats were popped @cycle " << u.cycle
                       << " — the unload must not start behind the gate");
        COAL_CHECK(u.dut.idle_q != 0,
                   "the unit left idle while the claim gate held @cycle "
                       << u.cycle);
    }
    COAL_CHECK(u.fifo.metas_popped == 0 && u.fifo.beats_popped == 0,
               "the blocked entry was consumed from the FIFO: "
                   << u.fifo.metas_popped << " metas, " << u.fifo.beats_popped
                   << " beats — the addr-FIFO occupancy a scheduler issue gate "
                      "reads must match the sim's");
    COAL_CHECK(u.fifo.meta_valid(),
               "the blocked entry no longer stands at the FIFO's meta head");

    // Release, and it proceeds.
    u.forced_busy = 0;
    u.run_until_drained(200, "gather-busy release");
    COAL_CHECK(u.claims == 1, "claim count after release was " << u.claims);
}

TEST_CASE("lsu_coalescer: a store is never gated by the gather busy vector",
          "[rtl][lsu_coal]") {
    Unit u;
    const uint32_t warp = 6;
    u.forced_busy = (1u << warp);  // held for the whole scenario
    u.push(coalesced_entry(warp, true));
    u.run_until_drained(200, "store under a busy gather buffer");
    COAL_CHECK(u.claims == 0, "a store claimed a gather buffer");
}

TEST_CASE("lsu_coalescer: an x0-destination load still claims", "[rtl][lsu_coal]") {
    // §5.2.1's drop rule executes at the gather file, on completion — not here.
    Unit u;
    Entry e = coalesced_entry(0, false);
    e.dest = 0;
    u.push(e);
    u.run_until_drained(200, "x0 load");
    COAL_CHECK(u.claims == 1,
               "an x0-destination load claimed " << u.claims
                                                 << " times; the drop rule is "
                                                    "the gather file's");
}

// ---------------------------------------------------------------------------
// BLOCKING PER WARP, AND FIFO CONSUMPTION
// ---------------------------------------------------------------------------
TEST_CASE("lsu_coalescer: entries are serviced one at a time, in order",
          "[rtl][lsu_coal]") {
    Unit u;
    u.push(grouped_entry(0, false));
    u.push(coalesced_entry(1, true));
    u.push(scattered_entry(2, false));
    u.push(grouped_entry(3, true));
    u.run_until_drained(4000, "in-order service");
    COAL_CHECK(u.fifo.metas_popped == 4,
               "not every entry was consumed: " << u.fifo.metas_popped);
    COAL_CHECK(u.fifo.beats_popped == 4 * kBeats,
               "the beat stream was not consumed four to the meta: "
                   << u.fifo.beats_popped);
}

TEST_CASE("lsu_coalescer: an empty FIFO parks the unit", "[rtl][lsu_coal]") {
    Unit u;
    u.push(coalesced_entry(1, false));
    u.run_until_drained(200, "single entry");
    for (int i = 0; i < 12; i++) {
        u.step();
        COAL_CHECK(u.dut.idle_q != 0, "idle_q fell with an empty FIFO");
        COAL_CHECK(u.dut.cmd_valid_q == 0, "a command stood with an empty FIFO");
        COAL_CHECK(u.dut.bh_pop == 0 && u.dut.mh_pop == 0,
                   "the empty FIFO was popped");
    }
}

// ---------------------------------------------------------------------------
// RANDOMIZED SWEEPS
// ---------------------------------------------------------------------------
TEST_CASE("lsu_coalescer: randomized mixed sweep", "[rtl][lsu_coal]") {
    for (uint32_t seed = 1; seed <= 6; seed++) {
        Unit u(0xC0A10000u + seed);
        u.knobs.retry_pct = 20;
        u.knobs.idle_refuse_pct = 25;
        std::mt19937 gen(0xBEE50000u + seed);

        int loads = 0;
        int stores = 0;
        int divergent = 0;
        int scattered_lines = 0;
        for (int n = 0; n < 10; n++) {
            Entry e;
            e.warp = gen() % kNumWarps;
            e.dest = gen() % 32u;
            e.is_store = (gen() % 2u) == 0u;
            e.size = 2;
            e.sgn = false;
            e.mask = (gen() % 4u == 0u) ? gen() : 0xFFFFFFFFu;
            if (e.mask == 0) {
                e.mask = 1u;  // the all-inactive case has its own directed test
            }
            // A pool of lines small enough that lanes group, wide enough that
            // several groups form.
            const uint32_t base = 0x10000u + (gen() % 8u) * 0x1000u;
            const uint32_t spread = 1u + (gen() % 6u);
            for (uint32_t i = 0; i < kLanes; i++) {
                e.addr[i] = base + (gen() % spread) * kLineBytes + (i % 32u) * 4u;
                e.data[i] = gen();
            }
            if (e.is_store) {
                stores++;
            } else {
                loads++;
            }
            if (e.mask != 0xFFFFFFFFu) {
                divergent++;
            }
            scattered_lines += static_cast<int>(reference_requests(e).size());
            u.push(e);
        }
        // The gather file releases promptly in this sweep: the hazard has its
        // own directed case, and here the point is grouping under retry and
        // refusal pressure.
        release_all_buffers(u);
        u.gb_busy = 0;

        // Buffers are released as soon as they are claimed, so the claim gate
        // never blocks: the sweep's subject is the election and the protocol.
        int64_t t = 0;
        const int want = u.pushed_count;
        while (t < 20000 && u.err.empty()) {
            u.gb_busy = 0;
            u.step();
            t++;
            if (u.entries_done == want && u.dut.idle_q != 0 &&
                !u.fifo.meta_valid()) {
                break;
            }
        }
        COAL_CHECK(u.err.empty(), "sweep seed " << seed << ": " << u.err);
        COAL_CHECK(u.entries_done == want,
                   "sweep seed " << seed << ": only " << u.entries_done
                                 << " of " << want << " entries serviced");
        COAL_CHECK(loads > 0 && stores > 0,
                   "sweep seed " << seed << " drove only one direction");
        COAL_CHECK(divergent > 0,
                   "sweep seed " << seed << " drove no divergent entry");
        COAL_CHECK(scattered_lines > 15,
                   "sweep seed " << seed << " produced too few line requests: "
                                 << scattered_lines);
    }
}

TEST_CASE("lsu_coalescer: randomized sweep with the gather hazard live",
          "[rtl][lsu_coal]") {
    // Buffers are released on a randomized delay after the claim, so the claim
    // gate genuinely blocks: consecutive entries for the same warp serialize
    // (§5.2.1's one-buffer-per-warp consequence).
    Unit u(0xC0A1BEEFu);
    u.knobs.retry_pct = 15;
    std::mt19937 gen(0x51DE5EEDu);

    for (int n = 0; n < 8; n++) {
        Entry e = grouped_entry(n % 2u, false);  // only two warps: forced reuse
        for (uint32_t i = 0; i < kLanes; i++) {
            e.data[i] = gen();
        }
        u.push(e);
    }

    std::deque<std::pair<int64_t, uint32_t>> release;
    int64_t t = 0;
    const int want = u.pushed_count;
    int blocked_cycles = 0;
    while (t < 20000 && u.err.empty()) {
        const uint32_t before = u.gb_busy;
        while (!release.empty() && release.front().first <= u.cycle) {
            u.gb_busy &= ~(1u << release.front().second);
            release.pop_front();
        }
        if (u.gb_busy != 0 && u.dut.cmd_valid_q == 0) {
            blocked_cycles++;
        }
        u.step();
        // A claim just latched: schedule its release a while later.
        const uint32_t newly = u.gb_busy & ~before;
        for (uint32_t w = 0; w < kNumWarps; w++) {
            if (((newly >> w) & 1u) != 0u) {
                release.emplace_back(u.cycle + 20 + (gen() % 30u), w);
            }
        }
        t++;
        if (u.entries_done == want && u.dut.idle_q != 0 && !u.fifo.meta_valid()) {
            break;
        }
    }
    COAL_CHECK(u.err.empty(), "gather-hazard sweep: " << u.err);
    COAL_CHECK(u.entries_done == want,
               "gather-hazard sweep: only " << u.entries_done << " of " << want
                                            << " entries serviced");
    COAL_CHECK(u.claims == want,
               "gather-hazard sweep: " << u.claims << " claims for " << want
                                       << " loads");
    COAL_CHECK(blocked_cycles > 20,
               "the gather hazard never actually blocked: " << blocked_cycles
                                                            << " cycles");
}
