// tb_lsu_coalescer — SMOKE coverage for rtl/core/lsu_coalescer.sv, the
// coalescing unit (spec §5.2's leader-election minimum-line-request rule and
// its per-warp blocking, §5.2.1's gather-buffer claim gate, §5.3.3's memoryless
// cache client face). The unit's exploration window is open — it has not seen
// its fit probe and the election cone is the shape most likely to move on a
// timing round — so per rtl/CLAUDE.md § Test-authoring timing this is the
// mechanical smoke gate: directed cases for each contract the module header
// states outright, plus randomized sweeps against a self-contained reference
// coalescer. SVA, mutation arms and the L2/L3 collateral are authored once the
// unit settles.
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
//   randomized 2–10 cycles by default and pinned by the directed cases, which
//   is the only property of it this unit can see. The stub also owns
//   `cmd_dtake` — see THE PAYLOAD IS A BEAT BUS below.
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
// ---------------------------------------------------------------------------
// THE PAYLOAD IS A BEAT BUS, AND THE STUB DRIVES ITS TRIGGER
//
// A store's 32 lane words do not stand on a wide pin. `cmd_wbeat_q` carries ONE
// eight-lane group, and the schedule is the cache's to start: beat 0 stands
// while the command is presented, `cmd_dtake` marks the cycle the payload
// becomes consumable, and beat p then stands during cycle dtake+p. So the stub
// is a PRODUCER on this face and owns the input contract the module header
// states — at most one pulse per attempt, stores only, never inside an active
// walk — which the harness asserts against itself as well as driving.
//
// WHERE THE STUB PUTS THE PULSE. `lsu_l1` publishes its outcome one cycle after
// the grant that consumes the payload (`attempt_retire` -> `cmd_done_q`), so
// the faithful offset is OUTCOME − 1: the walk then outlives the attempt by two
// cycles and straddles both the seat handover and the freed slot's refill,
// which are the two windows the bank's read-during-write argument rests on. The
// randomized sweeps roll the offset anywhere inside the attempt instead, since
// every position in it is legal by the contract. Acceptance is refused while a
// walk is in flight, which is how the stub honors the spacing the real cache's
// six-cycle client cadence gives for free.
//
// WHAT THE PER-CYCLE PAYLOAD CHECK PINS, everywhere, not just in the directed
// cases below:
//   - during a walk, beat p is the DTAKE-LATCHED entry's lanes p*8 .. p*8+7 —
//     not the entry the seat has since moved to, and not the entry that has
//     since refilled the freed slot's rows;
//   - outside a walk, whenever a command is presented or its attempt is in
//     flight, the pin carries the SENIOR entry's beat 0 (the payload's form of
//     the fields-held rule);
//   - a bounced attempt takes no pulse at all, so its re-presentation finds
//     beat 0 still standing.
//
// ---------------------------------------------------------------------------
// THE SCOREBOARD IS TWO-SLOT, AND FIFO-ORDERED
//
// §5.2's blocking is per WARP, not per unit: the coalescer holds two entry
// slots and may unload and elect a DIFFERENT warp's entry while the incumbent's
// line requests are still in flight. So the scoreboard is a QUEUE of in-flight
// entries, at most two deep, and each role is checked against a different end
// of it:
//
//   THE SENIOR is the queue's FRONT — the older entry, the sole owner of the
//   cache face. Every acceptance, every held field, every warp-constant wide
//   pin and every `cmd_tag_q` is checked against the FRONT and nothing else,
//   which is how "line requests issue in FIFO entry order" and "a parked junior
//   never presents early" are tested rather than assumed.
//   THE FILLING SLOT is the queue's BACK — the entry whose unload just closed.
//   §5.2.1's claim (`gcl_warp_q` / `gcl_dest_q` / `gcl_mask_q`) is checked
//   against the BACK, so a claim that showed the presenting slot's fields
//   instead of the filling slot's fails here.
//
// THE LEGAL-PULL CONDITION IS THE START GATE, checked on the first beat pop of
// every entry (the cycle after the gate fired):
//   - at most two entries in flight in the unit, ever;
//   - no OCCUPIED slot holds the pulled entry's warp. A slot whose last line
//     request retired on the gate's own cycle is FREEING, not occupied — the
//     scoreboard retires it at that edge, so a legal same-warp successor starts
//     its unload on the following cycle and an early one fails;
//   - a LOAD is never pulled while `gb_busy_q` names its warp.
// An overlap with a DIFFERENT warp's in-flight entry is legal by construction
// and is what the cadence rests on (divergence K4).
//
// WHAT THE PER-CYCLE CHECKER PINS, on every cycle of every scenario:
//   - an accepted command matches the reference request the SENIOR entry is up
//     to, in line address, lane mask, direction, size, signedness and tag;
//   - `cmd_tag_q` names the PRESENTING (senior) entry's warp whenever a command
//     stands — the junior's warp appearing there is a FIFO-order violation;
//   - the WIDE OFFSET PIN carries all 32 lanes of the senior entry's byte
//     offsets — not just the masked ones — and is identical across every
//     request of one warp (the warp-constancy claim that buys the second copy's
//     absence); the store words carry the same claim one beat at a time, since
//     a multi-group entry restreams rows 0..3 at every group's pulse;
//   - VALID FALLS AT ACCEPTANCE + 1, with no exception anywhere;
//   - NO cmd_* FIELD MOVES between an acceptance and its outcome, whether or
//     not valid is standing. That is the §5.3.3 window the cache snapshots
//     inside, and with two slots it is also the check that the seat mux never
//     shows the junior's registers mid-attempt;
//   - a load claims its gather buffer exactly once, before that ENTRY's first
//     acceptance, with the residual seed as the expected mask, and never while
//     that warp's buffer is busy; a store and a fully-inactive entry claim
//     nothing at all;
//   - the FIFO is consumed four beats to the meta, in step;
//   - A RETRY DOES NOT RE-ELECT. Every retry outcome in every scenario is
//     followed by a re-presentation on the VERY NEXT CYCLE carrying a
//     BIT-IDENTICAL command record — line, mask, offsets, tag and meta, with
//     the payload pointer still standing on beat 0.
//     That is the whole content of "the presentation registers are deliberately
//     untouched", and it is what makes the retry path cost one cycle where a
//     retire costs three.
//
// THE ELECTION'S AND THE UNIT'S CYCLE COUNTS are pinned as equalities in their
// own directed scenarios below: meta pop -> first presentation is +3 (four
// unload beats having already run, then ELECT, then MATCH, then the registered
// rise — divergence K1); a retired request's successor stands +1 cycle after
// its outcome, the same as a retried one, because the shadow election ran its
// ELECT/MATCH pair under the predecessor's attempt and the outcome edge only
// promotes it (K3); successive single-group entries from DISTINCT warps are
// accepted one every 6 cycles (K2), and successive entries from the SAME warp
// serialize at 12.
//
// THE SHADOW'S FALLBACK is what an attempt window shorter than the pair costs:
// a retire that lands before the pair stands walks the committed ELECT/MATCH
// pair and its successor stands at +3 instead. The stub's default 2-cycle
// minimum window is well under `lsu_l1`'s real 4-cycle floor, so the sweeps
// exercise that path continuously while the directed cases below pin the
// promoted one.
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
// (so OFF_W 7 and LINE_ADDR_W 25), NUM_WARPS 8 (WARP_W 3), ENTRIES 4
// (ENTRY_W 2), CLIENT_TAG_W 16.
//
// THE GATHER FILE IS INDEXED BY ROW = {warp, entry} = warp * ENTRIES + entry:
// `gb_busy_q` carries one bit per row, the claim names both fields, and the
// command tag carries `{entry, warp}` in its low five bits (THE TAG
// CONVENTION). The stub gather file below models the whole row space, because
// the DUT's start gate reads a warp's ENTRIES-bit slice and its claim takes
// the LOWEST FREE bit of it.
// ---------------------------------------------------------------------------
constexpr uint32_t kLanes = 32;
constexpr uint32_t kBeatLanes = 8;
constexpr uint32_t kBeats = 4;
constexpr uint32_t kNumWarps = 8;
constexpr uint32_t kEntries = 4;
constexpr uint32_t kRows = kNumWarps * kEntries;

// The flat row index and the busy-vector bit that names it.
constexpr uint32_t row_of(uint32_t warp, uint32_t entry) {
    return warp * kEntries + entry;
}
constexpr uint32_t warp_slice(uint32_t warp) {
    return ((1u << kEntries) - 1u) << (warp * kEntries);
}
// The tag `lsu_coalescer` must build for a (warp, entry) claim.
constexpr uint32_t tag_of(uint32_t warp, uint32_t entry) {
    return warp | (entry << 3);
}
constexpr uint32_t kOffW = 7;
constexpr uint32_t kLineBytes = 1u << kOffW;
constexpr uint32_t kLineAddrMask = (1u << (32 - kOffW)) - 1u;
constexpr int kBeatWords = 16;   // 512 b addr-FIFO beat record
constexpr int kWBeatWords = 8;   // 256 b store-payload beat (BEAT_LANES words)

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

// A single-group entry on a line of its own, so a scoreboard that confused two
// overlapping entries would see the wrong line address rather than a match.
Entry coalesced_entry_at(uint32_t warp, bool is_store, uint32_t line_index) {
    Entry e = coalesced_entry(warp, is_store);
    for (uint32_t i = 0; i < kLanes; i++) {
        e.addr[i] = 0x40000u + line_index * kLineBytes + i * 4u;
        e.data[i] ^= line_index * 0x11111111u;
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

    bool operator==(const HeldCmd& o) const {
        return is_store == o.is_store && line == o.line && size == o.size &&
               sgn == o.sgn && mask == o.mask && tag == o.tag && off == o.off;
    }
};

struct Knobs {
    int retry_pct = 0;        // chance an outcome is a retry
    int idle_refuse_pct = 0;  // chance an idle cycle refuses (tg_cmd_stall)
    int min_attempt = 2;      // attempt window, in cycles
    int max_attempt = 10;
    // Where inside the attempt the payload pulse lands. The default is the
    // shape `lsu_l1` actually produces (its outcome is the grant's next cycle,
    // and the grant is what pulses), so the walk straddles the outcome by two
    // cycles; the sweeps roll it anywhere in [0, span-1] instead.
    bool dtake_rand = false;
};

// ---------------------------------------------------------------------------
// One in-flight entry, as the scoreboard tracks it. At most two of these exist
// at once — the queue's FRONT is the SENIOR (the cache face's owner) and its
// BACK is the FILLING slot (the claim face's owner).
// ---------------------------------------------------------------------------
struct InFlight {
    Entry e;
    std::vector<LineReq> exp;
    size_t exp_idx = 0;  // requests already retired
    bool saw_claim = false;
    bool saw_accept = false;
    bool have_pins = false;
    // The gather entry the DUT chose for this load, latched at its claim: every
    // one of this entry's command tags must carry the same one.
    uint32_t entry = 0;
    bool have_entry = false;
    std::array<uint32_t, kLanes> pin_off{};
    int64_t meta_pop_cycle = -1;
    int64_t claim_cycle = -1;
    int64_t done_cycle = -1;  // the final retire's outcome cycle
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
    // One bit per ROW = {warp, entry}; the DUT reads a warp's contiguous
    // kEntries-bit slice and claims the LOWEST FREE bit of it.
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

    // --- the payload beat bus (this stub is the PRODUCER of `cmd_dtake`) ----
    // `dtake_at` is the cycle the pulse is scheduled for, rolled at acceptance
    // because the pulse may land on that very cycle. `walk_from` names the
    // cycle a walk started and `walk_data` is a COPY of the entry that was the
    // senior when it started — a copy, so a scoreboard entry that has since
    // retired, or a slot that has since been refilled, cannot launder a wrong
    // stream into the expectation.
    int64_t dtake_at = -1;
    int64_t walk_from = -1;
    std::array<uint32_t, kLanes> walk_data{};
    // Acceptance is refused for the walk's duration, which is the stub's way of
    // honoring "never inside an active walk" — the real cache gets the spacing
    // from its own six-cycle client cadence.
    int64_t walk_busy_until = -1;
    int dtakes = 0;
    std::vector<int64_t> dtake_cycles;
    // The attempt's shape, rolled at acceptance rather than at the edge.
    int attempt_span = 0;
    bool attempt_is_store = false;

    // --- the two-slot scoreboard --------------------------------------------
    // `live` is the unit's in-flight entries in FIFO order: front = SENIOR,
    // back = FILLING. `pending` is what has been pushed but not yet pulled.
    std::deque<InFlight> live;
    std::vector<InFlight> completed;
    std::deque<Entry> pending;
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
    std::vector<int64_t> accept_cycles;
    std::vector<uint32_t> accept_tags;
    std::vector<int64_t> unload_start_cycles;
    std::vector<int64_t> claim_cycles;
    std::vector<uint32_t> claim_warps;
    std::vector<uint32_t> claim_face_tags;  // cmd_tag_q as of the claim pulse
    // The §5.2 entry-retire pulse: the only completion a STORE or a seed-empty
    // LOAD has, and the sole input to §4.3's per-warp LSU-outstanding
    // decrement. Recorded as a (cycle, warp) stream so a case can assert WHICH
    // warp each pulse named, not merely how many pulses fired.
    std::vector<int64_t> eret_cycles;
    std::vector<uint32_t> eret_warps;
    // The pulse's scoreboard, kept PER WARP because that is the granularity
    // §4.3's counter works at: a pulse that names the wrong warp balances in
    // total and still wedges two warps, so a bare count cannot stand in.
    std::array<int, kNumWarps> eret_expect{};
    std::array<int, kNumWarps> eret_seen{};
    // The same events in FIFO completion order. Entries complete in order, so a
    // store-only scenario's pulses are a strict sequence and a case can assert
    // WHICH warp each pulse named rather than only how many each got.
    std::vector<uint32_t> eret_expect_seq;
    bool prev_valid = false;
    int64_t last_accept_cycle = -1;
    // The retry an outcome has just declared, with the whole command record
    // that must survive it untouched. -1 = no retry awaiting re-presentation.
    int64_t retry_at = -1;
    HeldCmd retry_cmd;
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
        dut.cmd_dtake = 0;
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
        dut.gb_busy_q = gb_busy | forced_busy;
        dut.cmd_done_q = done_q ? 1 : 0;
        dut.cmd_retry_q = retry_q ? 1 : 0;
        dut.cmd_reason_q = static_cast<uint8_t>(retry_q ? 1 : 0);
    }

    // Resolve the DUT's outputs, then the two combinational-backward wires.
    // The attempt's shape is rolled HERE rather than at the edge: the payload
    // pulse may land on the acceptance cycle itself, and whether the attempt
    // bounces decides whether it lands at all.
    void settle() {
        dut.clk = 0;
        dut.cmd_dtake = 0;
        dut.eval();
        idle_refuse = !l1_busy && (pct() < knobs.idle_refuse_pct);
        const bool walking = cycle <= walk_busy_until;
        dut.cmd_stall = (l1_busy || idle_refuse || walking) ? 1 : 0;
        dut.eval();

        if (dut.cmd_valid_q != 0 && dut.cmd_stall == 0) {
            roll_attempt();
        }
        dut.cmd_dtake = (dtake_at >= 0 && cycle == dtake_at) ? 1 : 0;
        if (dut.cmd_dtake != 0) {
            start_walk();
        }
        dut.eval();
    }

    // The attempt window and its disposition, plus where the payload pulse goes.
    void roll_attempt() {
        attempt_span =
            knobs.min_attempt +
            static_cast<int>(rng() % static_cast<uint32_t>(
                                 knobs.max_attempt - knobs.min_attempt + 1));
        if (forced_retries > 0) {
            forced_retries--;
            forced_retries_used++;
            pending_retry = true;
        } else {
            pending_retry = (pct() < knobs.retry_pct);
        }
        attempt_is_store = dut.cmd_is_store_q != 0;
        dtake_at = -1;
        // A BOUNCED ATTEMPT TAKES NO PULSE — that is what leaves beat 0
        // standing for its re-presentation — and a LOAD has no payload at all.
        if (attempt_is_store && !pending_retry) {
            int off = attempt_span - 1;
            if (knobs.dtake_rand) {
                off = static_cast<int>(rng() %
                                       static_cast<uint32_t>(attempt_span));
            }
            dtake_at = cycle + off;
        }
    }

    // Latch what the walk must stream, and assert the contract this stub owns.
    void start_walk() {
        if (cycle <= walk_busy_until) {
            fail("the harness pulsed cmd_dtake inside an active walk — the "
                 "pulse's input contract forbids re-arming the pointer "
                 "mid-walk");
            return;
        }
        if (live.empty()) {
            fail("the harness pulsed cmd_dtake with no entry in flight");
            return;
        }
        dtakes++;
        dtake_cycles.push_back(cycle);
        walk_from = cycle;
        walk_data = live.front().e.data;
        walk_busy_until = cycle + kBeats - 1;
        dtake_at = -1;
    }

    bool walking() const {
        return walk_from >= 0 && cycle >= walk_from &&
               cycle < walk_from + static_cast<int64_t>(kBeats);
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
        }
        return c;
    }

    // The eight lanes standing on the payload pin this cycle.
    std::array<uint32_t, kBeatLanes> sample_wbeat() {
        std::array<uint32_t, kBeatLanes> b{};
        for (int w = 0; w < kWBeatWords; w++) {
            b[static_cast<size_t>(w)] = dut.cmd_wbeat_q[w];
        }
        return b;
    }

    void fail(const std::string& m) {
        if (err.empty()) {
            err = m + " @cycle " + std::to_string(cycle);
        }
    }

    // --- the payload pin, every cycle --------------------------------------
    // DURING A WALK the pin is the DTAKE-LATCHED entry's beat p, p counted from
    // the pulse. That is the whole content of "`dsel_q` is latched at the
    // dtake, not read live" and of the freed-slot refill's sequential-lead
    // argument: the seat may have moved to the other slot and the walk's own
    // slot may already be taking a new entry's unload beats into rows 0, 1, ...
    // while these rows are read, and neither may reach the stream.
    //
    // OUTSIDE A WALK, whenever the senior is presenting or its attempt is in
    // flight, the pin stands on that entry's BEAT 0 — the payload's form of the
    // fields-held rule, and what makes a bounced attempt's re-presentation find
    // its payload where it left it.
    void check_payload_beat() {
        const std::array<uint32_t, kBeatLanes> got = sample_wbeat();
        if (walking()) {
            const size_t p = static_cast<size_t>(cycle - walk_from);
            for (size_t j = 0; j < kBeatLanes; j++) {
                const uint32_t want = walk_data[p * kBeatLanes + j];
                if (got[j] != want) {
                    fail("cmd_wbeat_q beat " + std::to_string(p) + " lane " +
                         std::to_string(j) + " was " + hex(got[j]) + ", want " +
                         hex(want) + " — a walk streams the entry the DTAKE "
                         "latched, whatever the seat and the bank's rows have "
                         "done since");
                    return;
                }
            }
            return;
        }
        if (live.empty() || (dut.cmd_valid_q == 0 && !holding)) {
            return;
        }
        const InFlight& f = live.front();
        for (size_t j = 0; j < kBeatLanes; j++) {
            if (got[j] != f.e.data[j]) {
                fail("cmd_wbeat_q lane " + std::to_string(j) + " was " +
                     hex(got[j]) + ", want the presented entry's BEAT 0 value " +
                     hex(f.e.data[j]) +
                     " — with no walk in flight the pointer stands at 0");
                return;
            }
        }
    }

    // --- the per-cycle checker, run after settle() -------------------------
    void check() {
        // VALID FALLS AT ACCEPTANCE + 1. `cmd_stall` falls again on the outcome
        // cycle, so a producer that held valid through the attempt window would
        // have its command accepted a second time there.
        if (last_accept_cycle >= 0 && cycle == last_accept_cycle + 1 &&
            dut.cmd_valid_q != 0) {
            fail("cmd_valid_q still stood the cycle after acceptance — the "
                 "registered producer must drop it at acceptance+1 (§5.3.3)");
            return;
        }

        // THE RETRY CONTRACT, checked wherever a retry happens rather than in
        // one scenario: a retry re-raises valid on the very next cycle with the
        // whole command record as it stood. A DUT that re-ran the election on a
        // retry would land a cycle late, a different mask, or both.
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
                const HeldCmd c = sample_cmd();
                if (!(c == retry_cmd)) {
                    fail("a retried command re-presented with line " +
                         hex(c.line) + " / mask " + hex(c.mask) + " / tag " +
                         hex(c.tag) + ", want the untouched " +
                         hex(retry_cmd.line) + " / " + hex(retry_cmd.mask) +
                         " / " + hex(retry_cmd.tag) +
                         " (or a wide pin moved) — the retry RE-ELECTED");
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
                retry_cmd = sample_cmd();
            } else {
                retire_cycles.push_back(cycle);
            }
        }

        // THE FIELDS ARE HELD TO THE OUTCOME, valid or not. The cache copies
        // the whole record into the MSHR at ALLOCATE and into the array's
        // operand record at GRANT, both strictly inside the attempt window, so
        // a pin that moved would corrupt a drain that has not happened yet.
        // With two slots this is also the check that the seat mux never shows
        // the junior's registers while the senior's attempt is in flight.
        if (holding) {
            const HeldCmd c = sample_cmd();
            if (!(c == held)) {
                fail("a cmd_* field changed while the attempt was in flight "
                     "(§5.3.3: the slot is the cache's only copy)");
                return;
            }
        }

        // THE ENTRY-RETIRE PULSE, recorded with the warp it named. §4.3's
        // per-warp counter is decremented by warp id, so a pulse that names the
        // wrong warp underflows one warp's counter and leaks another's — the
        // count alone cannot see it.
        if (dut.eret_valid_q != 0) {
            eret_cycles.push_back(cycle);
            eret_warps.push_back(dut.eret_warp_q);
            if (dut.eret_warp_q < kNumWarps) {
                eret_seen[dut.eret_warp_q]++;
            }
        }

        // THE CLAIM BELONGS TO THE FILLING SLOT — the queue's BACK. At most one
        // per load entry, before THAT entry's first acceptance, with the
        // residual seed as the expected mask, and never while that warp's
        // buffer is busy.
        if (dut.gcl_valid_q != 0) {
            claims++;
            claim_cycles.push_back(cycle);
            claim_warps.push_back(dut.gcl_warp_q);
            claim_face_tags.push_back(dut.cmd_tag_q);
            if (live.empty()) {
                fail("a gather claim was pulsed with no entry in flight");
                return;
            }
            InFlight& f = live.back();
            if (f.e.is_store) {
                fail("a STORE claimed a gather buffer (§5.2: stores use none)");
                return;
            }
            if (f.e.mask == 0) {
                fail("a fully-inactive entry claimed a gather buffer");
                return;
            }
            if (f.saw_claim) {
                fail("a second gather claim for one entry");
                return;
            }
            if (f.saw_accept) {
                fail("the gather claim trailed the entry's first line request "
                     "— the buffer must be armed before data can arrive");
                return;
            }
            const uint32_t slice = warp_slice(f.e.warp);
            if ((dut.gb_busy_q & slice) == slice) {
                fail("a gather claim was pulsed while that warp's whole ENTRY "
                     "SET was busy (§5.2.1's structural hazard)");
                return;
            }
            if (dut.gcl_warp_q != f.e.warp) {
                fail("gcl_warp_q was " + std::to_string(dut.gcl_warp_q) +
                     ", want the FILLING slot's warp " +
                     std::to_string(f.e.warp));
                return;
            }
            // §5.2.1's allocation: the LOWEST FREE entry of that warp's set,
            // and never one already claimed.
            uint32_t want_entry = 0;
            while (want_entry < kEntries &&
                   ((dut.gb_busy_q >> row_of(f.e.warp, want_entry)) & 1u) != 0u) {
                want_entry++;
            }
            if (dut.gcl_entry_q != want_entry) {
                fail("gcl_entry_q was " + std::to_string(dut.gcl_entry_q) +
                     ", want the LOWEST FREE entry " +
                     std::to_string(want_entry) + " of warp " +
                     std::to_string(f.e.warp) + " (busy vector " +
                     hex(dut.gb_busy_q) + ")");
                return;
            }
            f.entry = dut.gcl_entry_q;
            f.have_entry = true;
            if (dut.gcl_dest_q != f.e.dest) {
                fail("gcl_dest_q was " + std::to_string(dut.gcl_dest_q) +
                     ", want the FILLING slot's " + std::to_string(f.e.dest));
                return;
            }
            if (dut.gcl_mask_q != f.e.mask) {
                fail("gcl_mask_q was " + hex(dut.gcl_mask_q) +
                     ", want the FILLING slot's residual seed " +
                     hex(f.e.mask));
                return;
            }
            f.saw_claim = true;
            f.claim_cycle = cycle;
        }

        // EVERYTHING ON THE CACHE FACE BELONGS TO THE SENIOR — the queue's
        // FRONT. The wide pins are warp-constant: once an entry is presenting
        // they carry ALL 32 of its lanes and never move between its requests.
        if (dut.cmd_valid_q != 0) {
            if (live.empty()) {
                fail("a command stood with no entry in flight");
                return;
            }
            InFlight& f = live.front();
            const HeldCmd c = sample_cmd();
            // THE TAG CONVENTION: the WARP field always, and the ENTRY field
            // once this load's claim has named one. A store's entry field is a
            // don't-care (it claims nothing), so it is not pinned.
            if ((c.tag & 0x7u) != f.e.warp) {
                fail("cmd_tag_q was " + hex(c.tag) + " while the SENIOR entry's "
                     "warp is " + std::to_string(f.e.warp) +
                     " — line requests must issue in FIFO entry order, so a "
                     "parked junior may not present before the senior's final "
                     "retire");
                return;
            }
            if (f.have_entry && c.tag != tag_of(f.e.warp, f.entry)) {
                fail("cmd_tag_q was " + hex(c.tag) + ", want " +
                     hex(tag_of(f.e.warp, f.entry)) +
                     " — every line request of one entry must carry the SAME "
                     "gather entry its claim announced");
                return;
            }
            if (c.tag >= (1u << 5)) {
                fail("cmd_tag_q was " + hex(c.tag) +
                     " — the bits above the warp and entry fields must be zero");
                return;
            }
            for (uint32_t i = 0; i < kLanes; i++) {
                if (c.off[i] != (f.e.addr[i] & (kLineBytes - 1u))) {
                    fail("cmd_off_q lane " + std::to_string(i) + " was " +
                         hex(c.off[i]) + ", want " +
                         hex(f.e.addr[i] & (kLineBytes - 1u)));
                    return;
                }
            }
            if (f.have_pins && c.off != f.pin_off) {
                fail("the warp-constant offset pin moved between two line "
                     "requests of one warp");
                return;
            }
            f.pin_off = c.off;
            f.have_pins = true;
        }

        // THE PAYLOAD BEAT BUS. Two rules, and the walk's wins where they
        // overlap, because a walk deliberately outlives its own attempt.
        check_payload_beat();
        if (!err.empty()) {
            return;
        }

        // An acceptance must be the SENIOR's next expected request.
        if (accepted()) {
            const HeldCmd c = sample_cmd();
            if (live.empty()) {
                fail("a command was accepted with no entry in flight");
                return;
            }
            InFlight& f = live.front();
            if (f.exp_idx >= f.exp.size()) {
                fail("a line request was accepted after the entry's residual "
                     "was empty — a duplicate or a phantom group");
                return;
            }
            const LineReq& w = f.exp[f.exp_idx];
            if (c.line != (w.line & kLineAddrMask)) {
                fail("cmd_line_addr_q was " + hex(c.line) + ", want " +
                     hex(w.line & kLineAddrMask) + " (request " +
                     std::to_string(f.exp_idx) + ")");
                return;
            }
            if (c.mask != w.mask) {
                fail("cmd_mask_q was " + hex(c.mask) + ", want the leader's "
                     "match mask " + hex(w.mask) + " (request " +
                     std::to_string(f.exp_idx) + ")");
                return;
            }
            if (c.is_store != f.e.is_store || c.size != f.e.size ||
                c.sgn != f.e.sgn) {
                fail("the command's direction/size/signedness did not match "
                     "the entry's meta");
                return;
            }
            if (!f.e.is_store && f.e.mask != 0 && !f.saw_claim) {
                fail("a LOAD's line request was accepted before its gather "
                     "buffer was claimed (§5.2.1)");
                return;
            }
            f.saw_accept = true;
            accept_cycles.push_back(cycle);
            accept_tags.push_back(c.tag);
        }
    }

    // --- the legal-pull condition, checked on an entry's first beat pop -----
    // The start gate fired on the cycle BEFORE this one, and a slot freeing on
    // that cycle is not an occupied slot: the scoreboard retires such an entry
    // at that same edge, so the queue read here is exactly the gate's own view.
    void check_start_gate() {
        if (pending.empty()) {
            fail("the DUT began unloading an entry the harness never pushed");
            return;
        }
        const Entry& n = pending.front();
        if (live.size() >= 2) {
            fail("a third entry began unloading with two already in flight — "
                 "the unit holds exactly two entry slots");
            return;
        }
        for (const InFlight& f : live) {
            if (f.e.warp == n.warp) {
                fail("warp " + std::to_string(n.warp) +
                     "'s next entry began unloading while that warp's previous "
                     "entry still had line requests outstanding — §5.2 blocks "
                     "per WARP, and only a DIFFERENT warp may overlap");
                return;
            }
        }
        const uint32_t slice = warp_slice(n.warp);
        if (!n.is_store && (dut.gb_busy_q & slice) == slice) {
            fail("a LOAD began unloading while warp " + std::to_string(n.warp) +
                 "'s whole gather ENTRY SET was busy (§5.2.1's structural "
                 "hazard)");
            return;
        }
    }

    // --- the edge ----------------------------------------------------------
    void advance() {
        const bool bpop = dut.bh_pop != 0;
        const bool mpop = dut.mh_pop != 0;
        const bool acc = accepted();
        const HeldCmd sampled = sample_cmd();
        const bool claim = dut.gcl_valid_q != 0;
        const uint32_t claim_row = row_of(dut.gcl_warp_q, dut.gcl_entry_q);
        // The outcome the cache is publishing on THIS cycle. Its bookkeeping is
        // applied at the end of it, so the scoreboard's view of who owns the
        // cache face matches the DUT's for the whole outcome cycle.
        const bool outcome_now = dut.cmd_done_q != 0;
        const bool outcome_retry = dut.cmd_retry_q != 0;
        const int64_t this_cycle = cycle;
        // An entry's unload starts on its first beat pop, four beats to the
        // entry, so a fresh entry is one whose predecessors popped a multiple
        // of four.
        const bool unload_start = bpop && (fifo.beats_popped % kBeats == 0);

        if (dut.rst_n != 0 && unload_start) {
            check_start_gate();
            if (!err.empty()) {
                return;
            }
            unload_start_cycles.push_back(cycle);
        }
        if (mpop) {
            meta_pop_cycles.push_back(cycle);
        }
        if (acc) {
            last_accept_cycle = cycle;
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

        // The outcome retires the SENIOR's request; a residual that emptied
        // ends the entry and frees its slot on this very edge.
        if (outcome_now) {
            holding = false;
            if (!outcome_retry) {
                if (live.empty()) {
                    fail("an outcome landed with no entry in flight");
                    return;
                }
                InFlight& f = live.front();
                f.exp_idx++;
                if (f.exp_idx == f.exp.size()) {
                    f.done_cycle = this_cycle;
                    // §5.2: a STORE's final retire is its entry-retire event —
                    // a load with live lanes is retired by its writeback.
                    if (f.e.is_store) {
                        eret_expect[f.e.warp]++;
                        eret_expect_seq.push_back(f.e.warp);
                    }
                    completed.push_back(f);
                    live.pop_front();
                    entries_done++;
                }
            }
        }

        // An entry becomes visible to the scoreboard at ITS meta pop, which
        // rides the last unload beat. A fully-inactive entry frees its slot at
        // that same edge and never joins the queue.
        if (mpop) {
            if (pending.empty()) {
                fail("the DUT pulled an entry the harness never pushed");
                return;
            }
            InFlight f;
            f.e = pending.front();
            pending.pop_front();
            f.exp = reference_requests(f.e);
            f.meta_pop_cycle = this_cycle;
            if (f.exp.empty()) {
                // A seed-empty entry, EITHER direction: it arms no claim, so
                // the pulse is its only completion (§5.2).
                eret_expect[f.e.warp]++;
                eret_expect_seq.push_back(f.e.warp);
                completed.push_back(f);
            } else if (live.size() >= 2) {
                fail("a third entry was pulled with two already in flight — "
                     "the unit holds exactly two entry slots");
                return;
            } else {
                live.push_back(f);
            }
        }

        // The gather file latches a claim on this edge, into the ROW the
        // claim named.
        if (claim) {
            gb_busy |= (1u << claim_row);
        }

        // The L1 stub: accept, then resolve after a randomized window.
        if (acc) {
            held = sampled;
            holding = true;
            l1_busy = true;
            // The window and the disposition were rolled at acceptance, in
            // `settle()`, because the payload pulse may share that cycle.
            resolve_at = cycle - 1 + attempt_span;
        }
        done_q = false;
        retry_q = false;
        if (l1_busy && cycle == resolve_at) {
            l1_busy = false;
            done_q = true;
            retry_q = pending_retry;
        }
    }

    // One full cycle.
    void step() {
        drive();
        settle();
        check();
        advance();
    }

    // The entry-retire pulse trails its completion edge by a registered cycle
    // (and by two when a retire and a seed-empty unload share an edge), so the
    // pulse stream is only complete a few cycles past the last completion.
    // Every drain runs this tail before the scoreboard is read.
    void settle_erets() {
        for (int i = 0; i < 8; i++) {
            step();
        }
    }

    // Per-warp equality between the pulses the unit owed and the pulses it
    // published. Total-count equality is deliberately NOT the check: a pulse
    // that names the wrong warp keeps the total and still underflows one
    // warp's §4.3 counter while leaking another's.
    std::string eret_mismatch() const {
        std::string out;
        for (uint32_t w = 0; w < kNumWarps; w++) {
            if (eret_expect[w] != eret_seen[w]) {
                out += " warp " + std::to_string(w) + ": expected " +
                       std::to_string(eret_expect[w]) + " entry-retire pulses, saw " +
                       std::to_string(eret_seen[w]) + ";";
            }
        }
        return out;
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

// A warp-id sequence, for the entry-retire cases' failure text.
std::string warp_seq(const std::vector<uint32_t>& v) {
    std::string s = "[";
    for (size_t i = 0; i < v.size(); i++) {
        if (i != 0) {
            s += ", ";
        }
        s += std::to_string(v[i]);
    }
    return s + "]";
}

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
    u.live.clear();
    u.completed.clear();
    u.gb_busy = 0;
    u.l1_busy = false;
    u.holding = false;
    u.done_q = false;
    u.retry_q = false;
    u.last_accept_cycle = -1;
    u.retry_at = -1;
    u.prev_valid = false;
    u.entries_done = 0;
    u.pushed_count = 0;
    u.dtake_at = -1;
    u.walk_from = -1;
    u.walk_busy_until = -1;
    u.dtakes = 0;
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

TEST_CASE("lsu_coalescer: a retired request's successor stands one cycle "
          "after the outcome", "[rtl][lsu_coal]") {
    Unit u;
    // A fixed attempt window keeps every outcome on a known cycle; the entry
    // forms four groups, so three retires are each followed by a successor. The
    // window is four cycles — `lsu_l1`'s own floor for a retiring attempt — so
    // every shadow pair is standing when its outcome lands and every successor
    // takes the promoted path. A window shorter than that is the fallback's
    // territory and belongs to the sweeps.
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
        COAL_CHECK(d == 1,
                   "request " << k << " stood " << d
                              << " cycles after its predecessor's outcome, "
                                 "expected 1: the outcome edge commits the "
                                 "residual AND promotes the pair the shadow "
                                 "election already stood, so no election cycle "
                                 "sits between the two requests");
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
    // pinned each re-presentation at outcome + 1 with the whole command record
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

TEST_CASE("lsu_coalescer: a bounced store takes no payload pulse and finds "
          "beat 0 still standing", "[rtl][lsu_coal]") {
    Unit u;
    u.knobs.min_attempt = 3;
    u.knobs.max_attempt = 3;
    u.forced_retries = 3;  // three bounces before the group is allowed to land
    Entry e = coalesced_entry_at(5, true, 70);
    for (uint32_t i = 0; i < kLanes; i++) {
        e.data[i] = 0xB0000000u + i * 3u;
    }
    u.push(e);
    u.run_until_drained(400, "bounced store");

    COAL_CHECK(u.forced_retries_used == 3,
               "the scenario forced " << u.forced_retries_used
                                      << " retries, expected 3");
    // FOUR presentations, ONE pulse. A bounce takes no pulse, so the pointer
    // never moves and beat 0 stands for every re-presentation — which the
    // per-cycle payload checker verified on each of those cycles, against the
    // entry's own row 0 rather than against whatever the pin last carried.
    COAL_CHECK(u.valid_rise_cycles.size() == 4,
               "the group presented " << u.valid_rise_cycles.size()
                                      << " times, expected 4");
    COAL_CHECK(u.dtakes == 1,
               "the run pulsed " << u.dtakes
                                 << " payload takes, expected exactly one — "
                                    "three bounced attempts must take none");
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
TEST_CASE("lsu_coalescer: a load stalls while its warp's gather entry set is "
          "full", "[rtl][lsu_coal]") {
    Unit u;
    const uint32_t warp = 5;
    // The WHOLE set: at ENTRIES buffers per warp nothing short of a full set
    // may block a load, and the partial-set case below is what says so.
    u.forced_busy = warp_slice(warp);
    u.push(coalesced_entry(warp, false));

    // Under the forced hazard the entry is not touched at all: §5.2.1's gate is
    // tested on the meta head BEFORE the pull, so the entry stays queued (the
    // sim's claim-before-pop), the unit stays parked in idle, and neither head
    // is popped for as long as the set is full.
    for (int i = 0; i < 40; i++) {
        u.step();
        COAL_CHECK(u.err.empty(), "gather-busy stall: " << u.err);
        COAL_CHECK(u.dut.gcl_valid_q == 0,
                   "a claim was pulsed while the entry set was full @cycle "
                       << u.cycle);
        COAL_CHECK(u.dut.cmd_valid_q == 0,
                   "a line request stood while the claim was blocked @cycle "
                       << u.cycle);
        COAL_CHECK(u.dut.mh_pop == 0,
                   "the blocked entry's meta was popped @cycle " << u.cycle
                       << " — a load must hold its FIFO entry while its "
                          "gather entry set is full");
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

TEST_CASE("lsu_coalescer: a load proceeds while its warp's entry set is only "
          "partly claimed", "[rtl][lsu_coal]") {
    // The counterpart of the full-set stall: with three of four entries held,
    // the load must run and must claim the one free entry — a gate that still
    // read a single busy bit would deadlock here.
    for (uint32_t free_entry = 0; free_entry < kEntries; free_entry++) {
        Unit u;
        const uint32_t warp = 3;
        u.forced_busy = warp_slice(warp) & ~(1u << row_of(warp, free_entry));
        u.push(coalesced_entry(warp, false));
        u.run_until_drained(200, "partial entry set");
        COAL_CHECK(u.claims == 1,
                   "the load claimed " << u.claims << " times with entry "
                                       << free_entry << " free");
    }
}

TEST_CASE("lsu_coalescer: a store is never gated by the gather busy vector",
          "[rtl][lsu_coal]") {
    Unit u;
    const uint32_t warp = 6;
    u.forced_busy = warp_slice(warp);  // held for the whole scenario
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
// FIFO ORDER AND CONSUMPTION
// ---------------------------------------------------------------------------
TEST_CASE("lsu_coalescer: entries are serviced in FIFO order, at most two in "
          "flight", "[rtl][lsu_coal]") {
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
// THE TWO-SLOT SCHEDULE (§5.2's per-warp blocking, §5.3.3's client cadence)
//
// The claims below are the reason the second slot exists, and each is pinned as
// an equality on cycle numbers the harness recorded — not as a bound. None of
// them survives a coalescer that completed in zero cycles or that dropped the
// start gate: a zero-latency unit would show interval 0 rather than 6, and a
// gate-less one would overlap the same warp rather than serializing at 12.
// ---------------------------------------------------------------------------
TEST_CASE("lsu_coalescer: distinct-warp single-group entries are accepted one "
          "every six cycles", "[rtl][lsu_coal]") {
    Unit u;
    // A fixed five-cycle outcome latency, which is the L1 client face's own
    // attempt window: the cadence under test is the UNIT's turnaround hiding
    // underneath it, not the stub's.
    u.knobs.min_attempt = 5;
    u.knobs.max_attempt = 5;
    for (uint32_t w = 0; w < kNumWarps; w++) {
        u.push(coalesced_entry_at(w, false, w));
    }
    u.run_until_drained(600, "steady-state cadence");

    COAL_CHECK(u.accept_cycles.size() == kNumWarps,
               "the run accepted " << u.accept_cycles.size()
                                   << " line requests, expected one per entry ("
                                   << kNumWarps << ")");
    // The COLD START is K1's and is exempt from the interval claim: the first
    // entry's first command stands three cycles after its meta pop, which the
    // election-schedule case above pins. From the second acceptance on, the
    // junior's unload and first election have run underneath the incumbent's
    // attempt and the seat is the only serialization left.
    COAL_CHECK(u.valid_rise_cycles[0] - u.meta_pop_cycles[0] == 3,
               "the cold-start entry did not stand its first request at meta "
               "pop + 3 (K1)");
    for (size_t k = 1; k < u.accept_cycles.size(); k++) {
        const int64_t d = u.accept_cycles[k] - u.accept_cycles[k - 1];
        COAL_CHECK(d == 6,
                   "entry " << k << " was accepted " << d
                            << " cycles after entry " << (k - 1)
                            << ", expected 6 — the cache's own client cadence, "
                               "which the two slots reach only if the successor "
                               "unloaded and elected under the incumbent's "
                               "attempt");
    }
    // And the overlap that buys it actually happened: every successor's entry
    // was pulled from the FIFO before its predecessor's outcome (divergence
    // K4). Without this the interval check could be satisfied by a serial unit
    // that merely happened to be fast.
    for (size_t k = 1; k < u.completed.size(); k++) {
        COAL_CHECK(u.completed[k].meta_pop_cycle < u.completed[k - 1].done_cycle,
                   "entry " << k << " was pulled at cycle "
                            << u.completed[k].meta_pop_cycle
                            << ", not before entry " << (k - 1)
                            << "'s outcome at " << u.completed[k - 1].done_cycle
                            << " — the entries never overlapped");
    }
}

TEST_CASE("lsu_coalescer: consecutive same-warp entries serialize",
          "[rtl][lsu_coal]") {
    Unit u;
    u.knobs.min_attempt = 5;
    u.knobs.max_attempt = 5;
    // Stores, so §5.2.1's gather hazard is out of the picture and the ONLY
    // thing that can serialize these is the start gate's same-warp term.
    for (uint32_t n = 0; n < 4; n++) {
        u.push(coalesced_entry_at(3, true, 8 + n));
    }
    u.run_until_drained(600, "same-warp serialization");

    COAL_CHECK(u.accept_cycles.size() == 4,
               "the run accepted " << u.accept_cycles.size()
                                   << " line requests, expected 4");
    COAL_CHECK(u.unload_start_cycles.size() == 4,
               "the run began " << u.unload_start_cycles.size()
                                << " unloads, expected 4");
    COAL_CHECK(u.completed.size() == 4,
               "the run completed " << u.completed.size()
                                    << " entries, expected 4");
    // NO OVERLAP: each entry's first beat pop is at or after its predecessor's
    // outcome cycle. The start decision may fire ON that cycle (a freeing slot
    // is not an occupied one), so the first beat lands the cycle after.
    for (size_t k = 1; k < u.unload_start_cycles.size(); k++) {
        COAL_CHECK(u.unload_start_cycles[k] >= u.completed[k - 1].done_cycle,
                   "entry " << k << " began unloading at cycle "
                            << u.unload_start_cycles[k] << ", before entry "
                            << (k - 1) << "'s outcome at "
                            << u.completed[k - 1].done_cycle
                            << " — §5.2 blocks per warp");
    }
    // THE SERIALIZED CADENCE: outcome (5) + slot free and restart (1) + four
    // unload beats + ELECT + MATCH + the registered rise = 12, against 6 for
    // distinct warps.
    for (size_t k = 1; k < u.accept_cycles.size(); k++) {
        const int64_t d = u.accept_cycles[k] - u.accept_cycles[k - 1];
        COAL_CHECK(d == 12,
                   "same-warp entry " << k << " was accepted " << d
                                      << " cycles after entry " << (k - 1)
                                      << ", expected 12 — the whole turnaround "
                                         "stacks on top of the attempt window "
                                         "when the successor may not start "
                                         "early");
    }
}

TEST_CASE("lsu_coalescer: a retry during a junior's overlap re-presents "
          "untouched and the junior still waits", "[rtl][lsu_coal]") {
    // Two windows: a two-cycle outcome catches the junior MID-UNLOAD, a
    // five-cycle one catches it parked in READY. Either way the senior owns the
    // face and the retry must not disturb a single field.
    for (int window : {2, 5}) {
        Unit u;
        u.knobs.min_attempt = window;
        u.knobs.max_attempt = window;
        u.forced_retries = 1;  // the senior's first attempt retries
        u.push(coalesced_entry_at(1, false, 20));
        u.push(coalesced_entry_at(2, false, 21));
        u.run_until_drained(600, "retry under junior overlap");

        COAL_CHECK(u.forced_retries_used == 1,
                   "the scenario forced " << u.forced_retries_used
                                          << " retries, expected 1");
        COAL_CHECK(u.completed.size() == 2,
                   "the run completed " << u.completed.size()
                                        << " entries, expected 2");
        // The overlap is real: the junior was pulled before the senior's final
        // retire, so the retry genuinely happened with a second entry in the
        // unit rather than in a quiet machine.
        COAL_CHECK(u.completed[1].meta_pop_cycle < u.completed[0].done_cycle,
                   "the junior was pulled at cycle "
                       << u.completed[1].meta_pop_cycle
                       << ", not before the senior's final retire at "
                       << u.completed[0].done_cycle
                       << " — the scenario never overlapped");
        // The retry's re-presentation at OUTCOME+1 with a bit-identical record
        // is pinned by the per-cycle checker; what this case adds is the ORDER:
        // the senior presents twice (the original and the retry) and only then
        // does the junior take the face.
        COAL_CHECK(u.accept_tags.size() == 3,
                   "the run accepted " << u.accept_tags.size()
                                       << " commands, expected 3 (the senior's "
                                          "attempt, its retry, the junior's)");
        COAL_CHECK(u.accept_tags[0] == 1 && u.accept_tags[1] == 1,
                   "the senior's retry was not re-presented under the senior's "
                   "own tag");
        COAL_CHECK(u.accept_tags[2] == 2,
                   "the junior's request carried tag " << u.accept_tags[2]
                                                       << ", expected warp 2");
        COAL_CHECK(u.accept_cycles[2] == u.completed[0].done_cycle + 1,
                   "the junior was accepted at cycle " << u.accept_cycles[2]
                       << ", expected the cycle after the senior's final retire "
                          "at " << u.completed[0].done_cycle
                       << " — a junior parked in READY inherits the seat "
                          "immediately, and never before");
    }
}

TEST_CASE("lsu_coalescer: a parked junior never presents before the senior's "
          "final retire", "[rtl][lsu_coal]") {
    Unit u;
    u.knobs.min_attempt = 5;
    u.knobs.max_attempt = 5;
    // A four-group senior gives the junior three whole extra attempt windows in
    // which to jump the queue; a single-group junior is elected and parked long
    // before the first of them ends.
    const Entry senior = grouped_entry(1, false);
    COAL_CHECK(reference_requests(senior).size() == 4,
               "the senior fixture does not form four groups");
    u.push(senior);
    u.push(coalesced_entry_at(2, false, 30));
    u.run_until_drained(600, "junior parked behind a multi-group senior");

    COAL_CHECK(u.accept_tags.size() == 5,
               "the run accepted " << u.accept_tags.size()
                                   << " commands, expected 5 (four groups plus "
                                      "the junior's one)");
    for (size_t k = 0; k < 4; k++) {
        COAL_CHECK(u.accept_tags[k] == 1,
                   "acceptance " << k << " carried tag " << u.accept_tags[k]
                                 << ", expected the senior's warp 1 — the "
                                    "junior jumped FIFO order");
    }
    COAL_CHECK(u.accept_tags[4] == 2,
               "the junior's request carried tag " << u.accept_tags[4]
                                                   << ", expected warp 2");
    // The junior was READY the whole time — pulled and elected long before the
    // senior's last outcome — so the ordering above is a decision the unit
    // made, not an artifact of the junior being late.
    COAL_CHECK(u.completed[1].meta_pop_cycle < u.completed[0].done_cycle,
               "the junior was pulled at cycle "
                   << u.completed[1].meta_pop_cycle
                   << ", not before the senior's final retire at "
                   << u.completed[0].done_cycle);
    COAL_CHECK(u.completed[1].claim_cycle < u.accept_cycles[1],
               "the junior's election had not even begun before the senior's "
               "second request — the scenario did not park a junior");
    COAL_CHECK(u.accept_cycles[4] == u.completed[0].done_cycle + 1,
               "the parked junior was accepted at cycle " << u.accept_cycles[4]
                   << ", expected the cycle after the senior's final retire at "
                   << u.completed[0].done_cycle);
}

// ---------------------------------------------------------------------------
// THE PAYLOAD WALK'S TWO OVERLAP WINDOWS
//
// Both rest on the same fact — the walk outlives the attempt that started it by
// two cycles — and each takes a different consequence of it. Neither survives a
// unit that read the seat live instead of latching it, and neither survives a
// bank whose refill overwrote a row the walk had not passed yet.
// ---------------------------------------------------------------------------
TEST_CASE("lsu_coalescer: a walk keeps streaming the freed slot's OLD entry "
          "while its successor refills the same rows", "[rtl][lsu_coal]") {
    Unit u;
    // A five-cycle window puts the pulse at acceptance+4 and the outcome at
    // acceptance+5, so the walk runs across the senior's final retire and into
    // the two cycles the refill's first beats occupy.
    u.knobs.min_attempt = 5;
    u.knobs.max_attempt = 5;

    // THREE entries, three warps: the senior STORE whose payload walks, a
    // junior that inherits the seat, and a third that the freeing cycle's start
    // gate admits into the senior's just-vacated slot. Distinct data patterns,
    // so a stream that picked up the refill's rows reads as a wrong value
    // rather than as a coincidence.
    Entry senior = coalesced_entry_at(1, true, 50);
    Entry junior = coalesced_entry_at(2, true, 51);
    Entry refill = coalesced_entry_at(4, true, 52);
    for (uint32_t i = 0; i < kLanes; i++) {
        senior.data[i] = 0x5E000000u + i;
        junior.data[i] = 0x10000000u + i;
        refill.data[i] = 0xEF000000u + i;
    }
    u.push(senior);
    u.push(junior);
    u.push(refill);
    u.run_until_drained(600, "freed-slot refill under a live walk");

    COAL_CHECK(u.completed.size() == 3,
               "the run completed " << u.completed.size()
                                    << " entries, expected 3");
    COAL_CHECK(u.dtakes == 3,
               "the run pulsed " << u.dtakes
                                 << " payload takes, expected one per store");
    // THE OVERLAP ACTUALLY HAPPENED. The third entry's unload begins on the
    // cycle after the senior's final retire — which is one cycle INTO the
    // senior's walk — so its first two beat writes land on rows the walk has
    // not read yet while it reads the two it has.
    COAL_CHECK(u.unload_start_cycles.size() == 3,
               "the run began " << u.unload_start_cycles.size()
                                << " unloads, expected 3");
    const int64_t refill_start = u.unload_start_cycles[2];
    const int64_t senior_done = u.completed[0].done_cycle;
    COAL_CHECK(refill_start == senior_done + 1,
               "the third entry began unloading at cycle "
                   << refill_start << ", expected the cycle after the senior's "
                                      "final retire at "
                   << senior_done
                   << " — without that the refill never overlaps the walk");
    // The walk started one cycle before the retire, so it is still streaming
    // rows 2 and 3 across the refill's first two row writes. The per-cycle
    // payload checker is what compared them; this states the window existed.
    COAL_CHECK(!u.dtake_cycles.empty() &&
                   u.dtake_cycles[0] == senior_done - 1,
               "the senior's payload take landed at cycle "
                   << (u.dtake_cycles.empty() ? -1 : u.dtake_cycles[0])
                   << ", expected one cycle before its retire at "
                   << senior_done);
    const int64_t walk_last = u.dtake_cycles[0] + kBeats - 1;
    COAL_CHECK(walk_last >= refill_start + 1,
               "the walk ended at cycle " << walk_last
                   << ", before the refill's second beat at "
                   << (refill_start + 1)
                   << " — the scenario did not overlap the bank's read and "
                      "write");
}

TEST_CASE("lsu_coalescer: the seat hands over mid-walk and the walk does not "
          "follow it", "[rtl][lsu_coal]") {
    Unit u;
    u.knobs.min_attempt = 5;
    u.knobs.max_attempt = 5;
    // A single-group STORE senior with a junior already parked in READY: the
    // final retire hands the seat over on its own edge, two cycles into the
    // walk, and the junior presents on the very next cycle. Beats 2 and 3 must
    // still come out of the slot the pulse latched. Distinct payload patterns
    // make a live-seat read show up as the junior's words on the pin.
    Entry senior = coalesced_entry_at(6, true, 60);
    Entry junior = coalesced_entry_at(7, true, 61);
    for (uint32_t i = 0; i < kLanes; i++) {
        senior.data[i] = 0xA5A50000u + i;
        junior.data[i] = 0x5A5A0000u + i;
    }
    u.push(senior);
    u.push(junior);
    u.run_until_drained(600, "seat handover under a live walk");

    COAL_CHECK(u.completed.size() == 2,
               "the run completed " << u.completed.size()
                                    << " entries, expected 2");
    COAL_CHECK(u.dtakes == 2, "the run pulsed " << u.dtakes
                                                << " payload takes, expected 2");
    // The junior was parked before the senior's outcome, so the handover was a
    // real one rather than an empty machine picking up a new entry later.
    COAL_CHECK(u.completed[1].meta_pop_cycle < u.completed[0].done_cycle,
               "the junior was pulled at cycle "
                   << u.completed[1].meta_pop_cycle
                   << ", not before the senior's final retire at "
                   << u.completed[0].done_cycle
                   << " — no seat handover was in flight");
    // THE HANDOVER LANDS INSIDE THE WALK: the seat moves on the outcome edge,
    // and the walk that began one cycle earlier still owes beats 2 and 3. The
    // per-cycle payload checker compared them against the senior's rows; what
    // is pinned here is that the two events genuinely coincided.
    const int64_t senior_done = u.completed[0].done_cycle;
    COAL_CHECK(u.valid_rise_cycles.size() == 2 &&
                   u.valid_rise_cycles[1] == senior_done + 1,
               "the junior presented at cycle "
                   << (u.valid_rise_cycles.size() > 1 ? u.valid_rise_cycles[1]
                                                      : -1)
                   << ", expected the cycle after the senior's retire at "
                   << senior_done);
    COAL_CHECK(!u.dtake_cycles.empty() &&
                   u.dtake_cycles[0] == senior_done - 1,
               "the senior's payload take landed at cycle "
                   << (u.dtake_cycles.empty() ? -1 : u.dtake_cycles[0])
                   << ", expected one cycle before its retire at "
                   << senior_done);
    // Beats 2 and 3 stand at the retire + 1 and + 2, i.e. strictly after the
    // seat has moved: the walk is still owed two rows when the junior takes the
    // face.
    COAL_CHECK(u.dtake_cycles[0] + kBeats - 1 == senior_done + 2,
               "the walk's last beat landed at cycle "
                   << (u.dtake_cycles[0] + kBeats - 1)
                   << ", expected two cycles past the handover at "
                   << senior_done);
}

TEST_CASE("lsu_coalescer: the claim face shows the filling slot while the tag "
          "shows the presenting one", "[rtl][lsu_coal]") {
    Unit u;
    u.knobs.min_attempt = 5;
    u.knobs.max_attempt = 5;
    // Distinct warps, distinct destinations and DISTINCT ACTIVE MASKS, so a
    // claim face wired to the presenting slot's registers instead of the
    // filling slot's is wrong in all three fields at once.
    Entry senior = coalesced_entry_at(1, false, 40);
    senior.dest = 9;
    Entry junior = coalesced_entry_at(2, false, 41);
    junior.dest = 17;
    junior.mask = 0x0F0F0F0Fu;
    COAL_CHECK(reference_requests(junior).size() == 1,
               "the junior fixture is not a single group");
    u.push(senior);
    u.push(junior);
    u.run_until_drained(600, "claim/tag field split");

    COAL_CHECK(u.claim_cycles.size() == 2,
               "the run pulsed " << u.claim_cycles.size()
                                 << " gather claims, expected one per load");
    COAL_CHECK(u.claim_warps[0] == 1 && u.claim_warps[1] == 2,
               "the claims did not carry the filling entries' warps in order");
    // THE SPLIT: on the junior's claim cycle the claim face shows the JUNIOR's
    // warp while `cmd_tag_q` — the presenting slot's — still shows the SENIOR's.
    // A single shared warp register cannot produce this cycle.
    COAL_CHECK(u.claim_face_tags[1] == 1,
               "cmd_tag_q read " << u.claim_face_tags[1]
                                 << " on the junior's claim cycle, expected the "
                                    "SENIOR's warp 1 — the claim and the tag "
                                    "are different slots' fields");
    // And the claim genuinely preceded the senior's outcome, which is the
    // whole reason the two faces can disagree.
    COAL_CHECK(u.claim_cycles[1] < u.completed[0].done_cycle,
               "the junior's claim fired at cycle " << u.claim_cycles[1]
                   << ", not before the senior's outcome at "
                   << u.completed[0].done_cycle
                   << " — the two faces never had to disagree");
    // Every acceptance's tag is the presenting entry's warp (the per-cycle
    // checker pins it; this states the resulting order outright).
    COAL_CHECK(u.accept_tags.size() == 2 && u.accept_tags[0] == 1 &&
                   u.accept_tags[1] == 2,
               "the accepted commands did not carry the presenting entries' "
               "warps in FIFO order");
}

// ---------------------------------------------------------------------------
// RANDOMIZED SWEEPS
// ---------------------------------------------------------------------------
TEST_CASE("lsu_coalescer: randomized mixed sweep", "[rtl][lsu_coal]") {
    for (uint32_t seed = 1; seed <= 6; seed++) {
        Unit u(0xC0A10000u + seed);
        u.knobs.retry_pct = 20;
        u.knobs.idle_refuse_pct = 25;
        // Every position inside the attempt is a legal place for the payload
        // pulse, so the sweep rolls it rather than sitting on the one shape
        // `lsu_l1` happens to produce.
        u.knobs.dtake_rand = true;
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
    // Buffers are released on a randomized delay long enough that a warp's
    // whole ENTRY SET fills, so the claim gate genuinely blocks: at ENTRIES
    // buffers per warp it takes ENTRIES outstanding loads of one warp to do it,
    // which is what this sweep's two-warp entry stream and slow releases build.
    Unit u(0xC0A1BEEFu);
    u.knobs.retry_pct = 15;
    u.knobs.dtake_rand = true;
    std::mt19937 gen(0x51DE5EEDu);

    for (int n = 0; n < 16; n++) {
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
    int full_set_cycles = 0;
    int multi_entry_cycles = 0;
    while (t < 40000 && u.err.empty()) {
        const uint32_t before = u.gb_busy;
        while (!release.empty() && release.front().first <= u.cycle) {
            u.gb_busy &= ~(1u << release.front().second);
            release.pop_front();
        }
        if (u.gb_busy != 0 && u.dut.cmd_valid_q == 0) {
            blocked_cycles++;
        }
        for (uint32_t w = 0; w < kNumWarps; w++) {
            const uint32_t slice = warp_slice(w);
            const uint32_t held = u.gb_busy & slice;
            if (held == slice) {
                full_set_cycles++;
            }
            if (held != 0u && (held & (held - 1u)) != 0u) {
                multi_entry_cycles++;
            }
        }
        u.step();
        // A claim just latched: schedule that ROW's release a while later. The
        // delay outlasts an entry's whole service, which is what lets a warp's
        // set fill rather than recycling one entry forever.
        const uint32_t newly = u.gb_busy & ~before;
        for (uint32_t r = 0; r < kRows; r++) {
            if (((newly >> r) & 1u) != 0u) {
                release.emplace_back(u.cycle + 260 + (gen() % 60u), r);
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
    COAL_CHECK(multi_entry_cycles > 100,
               "no warp ever held two gather ENTRIES at once, so the geometry "
               "this sweep exists to exercise went untouched: "
                   << multi_entry_cycles);
    COAL_CHECK(full_set_cycles > 0,
               "no warp's entry set ever filled, so the start gate's set-full "
               "term was never the thing that blocked: " << full_set_cycles);
}

// ---------------------------------------------------------------------------
// THE ENTRY-RETIRE PULSE (§5.2) — WHICH WARP, not just how many
// ---------------------------------------------------------------------------
// `eret_valid_q` / `eret_warp_q` is the ONLY completion a store or a seed-empty
// load has, and §4.3's per-warp LSU-outstanding counter is decremented BY WARP
// ID. A pulse that names the wrong warp therefore balances in total and still
// wedges two warps at once — the one over-decremented underflows its counter to
// all-ones and never becomes eligible again. Every case below keeps entries
// from DIFFERENT warps live in the two slots simultaneously, which is the only
// arrangement in which a mis-named pulse is distinguishable from a correct one.

TEST_CASE("lsu_coalescer: two warps' interleaved stores each retire their own "
          "warp", "[rtl][lsu_coal]") {
    Unit u;
    u.knobs.min_attempt = 5;
    u.knobs.max_attempt = 5;
    // Distinct lines per warp, so the two entries never share a group and the
    // overlap is genuine rather than an artefact of identical addresses.
    u.push(coalesced_entry_at(1, true, 1));
    u.push(coalesced_entry_at(0, true, 5));
    u.push(coalesced_entry_at(1, true, 2));
    u.push(coalesced_entry_at(0, true, 6));
    u.run_until_drained(600, "two-warp store interleave");
    u.settle_erets();

    COAL_CHECK(u.eret_mismatch().empty(),
               "two-warp store interleave:" << u.eret_mismatch());
    COAL_CHECK(u.eret_warps == u.eret_expect_seq,
               "two-warp store interleave: the pulses named "
                   << warp_seq(u.eret_warps) << ", expected "
                   << warp_seq(u.eret_expect_seq)
                   << " — every store's pulse must name the warp whose entry "
                      "retired, in FIFO completion order");
    // Non-vacuity: the overlap the case exists to create actually happened.
    for (size_t k = 1; k < u.completed.size(); k++) {
        COAL_CHECK(u.completed[k].meta_pop_cycle < u.completed[k - 1].done_cycle,
                   "entry " << k << " never overlapped its predecessor, so no "
                               "two warps were ever live in the unit together");
    }
}

TEST_CASE("lsu_coalescer: a store retiring beside another warp's load names the "
          "storing warp", "[rtl][lsu_coal]") {
    // The mix that separates the retire event from the warp field: a LOAD's
    // final retire publishes NOTHING (its writeback is the observable), so on a
    // cycle where one slot retires a load and the other a store, the single
    // pulse owed belongs to the STORE's warp. A unit that took the warp from
    // whichever slot happened to be freeing names the load's warp instead.
    Unit u;
    u.knobs.min_attempt = 5;
    u.knobs.max_attempt = 5;
    u.push(coalesced_entry_at(2, false, 1));  // warp 2 LOAD  — no pulse
    u.push(coalesced_entry_at(3, true, 5));   // warp 3 STORE — pulse names 3
    u.push(coalesced_entry_at(3, false, 2));  // warp 3 LOAD  — no pulse
    u.push(coalesced_entry_at(2, true, 6));   // warp 2 STORE — pulse names 2
    release_all_buffers(u);
    int64_t t = 0;
    const int want = u.pushed_count;
    while (t < 600 && u.err.empty()) {
        u.gb_busy = 0;
        u.step();
        t++;
        if (u.entries_done == want && u.dut.idle_q != 0 && !u.fifo.meta_valid()) {
            break;
        }
    }
    COAL_CHECK(u.err.empty(), "store/load mix: " << u.err);
    for (int i = 0; i < 8; i++) {
        u.gb_busy = 0;
        u.step();
    }

    COAL_CHECK(u.eret_mismatch().empty(), "store/load mix:" << u.eret_mismatch());
    COAL_CHECK(u.eret_warps == u.eret_expect_seq,
               "store/load mix: the pulses named " << warp_seq(u.eret_warps)
                   << ", expected " << warp_seq(u.eret_expect_seq)
                   << " — only the two STORES owe a pulse, each naming its own "
                      "warp");
    COAL_CHECK(u.eret_warps.size() == 2u,
               "store/load mix: " << u.eret_warps.size()
                                  << " pulses fired, expected 2 — a load with "
                                     "live lanes retires on its writeback and "
                                     "publishes no entry-retire event");
}

TEST_CASE("lsu_coalescer: a seed-empty entry retires its own warp beside "
          "another warp's traffic", "[rtl][lsu_coal]") {
    // The other publishing edge: a fully inactive entry (§2.6) completes at its
    // unload with no meta latched yet, so its warp comes from the FIFO's meta
    // HEAD rather than from a slot. Interleaved with another warp's stores, a
    // unit that read the wrong source names the neighbour.
    Unit u;
    u.knobs.min_attempt = 5;
    u.knobs.max_attempt = 5;
    u.push(coalesced_entry_at(4, true, 1));
    u.push(make_entry(6, false, 0));  // warp 6, no live lane
    u.push(coalesced_entry_at(4, true, 5));
    u.push(make_entry(7, true, 0));   // warp 7, no live lane
    // A seed-empty entry never enters `entries_done` — it has no request to
    // retire — so the drain condition is the two LIVE entries plus every meta
    // consumed, the idiom the fully-inactive case above uses.
    int64_t t = 0;
    while (t < 600 && u.err.empty()) {
        u.step();
        t++;
        if (u.entries_done == 2 && u.dut.idle_q != 0 && !u.fifo.meta_valid()) {
            break;
        }
    }
    COAL_CHECK(u.err.empty(), "seed-empty interleave: " << u.err);
    COAL_CHECK(u.fifo.metas_popped == 4,
               "seed-empty interleave: only " << u.fifo.metas_popped
                                              << " of 4 entries were consumed");
    u.settle_erets();

    COAL_CHECK(u.eret_mismatch().empty(),
               "seed-empty interleave:" << u.eret_mismatch());
    COAL_CHECK(u.eret_warps == u.eret_expect_seq,
               "seed-empty interleave: the pulses named "
                   << warp_seq(u.eret_warps) << ", expected "
                   << warp_seq(u.eret_expect_seq));
}

TEST_CASE("lsu_coalescer: the entry-retire pulses balance per warp across the "
          "randomized sweep", "[rtl][lsu_coal]") {
    // The directed cases above pin named arrangements; this one holds the same
    // per-warp invariant under retry, refusal and multi-group elections, where
    // the two slots change hands on schedules no directed case enumerates.
    for (uint32_t seed = 1; seed <= 6; seed++) {
        Unit u(0xC0A10000u + seed);
        u.knobs.retry_pct = 20;
        u.knobs.idle_refuse_pct = 25;
        u.knobs.dtake_rand = true;
        std::mt19937 gen(0xBEE50000u + seed);

        for (int n = 0; n < 10; n++) {
            Entry e;
            e.warp = gen() % kNumWarps;
            e.dest = gen() % 32u;
            e.is_store = (gen() % 2u) == 0u;
            e.size = 2;
            e.sgn = false;
            e.mask = (gen() % 4u == 0u) ? gen() : 0xFFFFFFFFu;
            const uint32_t base = 0x10000u + (gen() % 8u) * 0x1000u;
            const uint32_t spread = 1u + (gen() % 6u);
            for (uint32_t i = 0; i < kLanes; i++) {
                e.addr[i] = base + (gen() % spread) * kLineBytes + (i % 32u) * 4u;
                e.data[i] = gen();
            }
            u.push(e);
        }
        release_all_buffers(u);
        u.gb_busy = 0;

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
        COAL_CHECK(u.err.empty(), "eret sweep seed " << seed << ": " << u.err);
        for (int i = 0; i < 8; i++) {
            u.gb_busy = 0;
            u.step();
        }
        COAL_CHECK(u.eret_mismatch().empty(),
                   "eret sweep seed " << seed << ":" << u.eret_mismatch());
    }
}
