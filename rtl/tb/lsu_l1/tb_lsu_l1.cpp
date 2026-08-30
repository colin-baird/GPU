// tb_lsu_l1 — SMOKE coverage for rtl/core/lsu_l1.sv, the L1 data cache
// CONTROLLER (spec §5.3, §5.3.1, §5.3.2, §5.3.3, §5.3.4). The unit's
// exploration window is open (rtl/CLAUDE.md § Test-authoring timing), so this
// is the mechanical per-new-module gate rather than a directed L1 suite: one
// pass per §5.3 flow, the fill sequence and its drain replay, a chain drain,
// the two bounce outcomes against the three wait-in-place stalls, the §5.3.3
// memoryless rule and reset. SVA, mutation arms, L2 replay and L3 lockstep
// wait on the settled shape.
//
// THE DUT INSTANTIATES NOTHING. It is pure sequencing between six sibling
// faces, so this file STUBS all six, and every stub honors that sibling's
// PUBLISHED cycle contract — a stub that answered combinationally would make
// every timeline below wrong:
//
//   l1_tag_array   lookup at N -> verdict at N+2; `cmd_stall` refuses a
//                  command presented on a cycle an install targets its set;
//                  a real tag+valid array so hits and misses stay consistent.
//   l1_pin_file    both query ports publish at N+2; a real pin vector driven
//                  by the controller's set/clear ports.
//   l1_mshr        allocate at N -> result at N+1 (and the primary's own read
//                  request at N+1); entry read at N -> record at N+1; the
//                  drain candidate published one cycle behind the file; the
//                  receipt set by a line's last beat; `alloc_full` and
//                  `alloc_merge` combinational.
//   l1_data_array  a command granted at G publishes `out_valid_q` at
//                  G+BEATS+3; a SCATTER taps at G+4 .. G+BEATS+3; a FILL pops
//                  one skid beat per compose cycle, G+3 .. G+BEATS+2;
//                  `cmd_stall` is the regrant-at-G+BEATS rule plus the
//                  same-row-reader-behind-a-writer turnaround.
//   l1_fill_skid   a show-ahead head; a push at T is the head at T+1.
//   lsu_mem_cluster the response-metadata head with its pop, and the write
//                  slot with its combinational `wr_req_stall`.
//
// THE TIMELINES ARE EQUALITIES, NOT BOUNDS. Every number below is derived from
// the module header's own cycle accounting (and the UNTESTED.md registered
// divergences, which restate it) — never from observed DUT behavior — and each
// is asserted in NEGATIVE SPACE as well: the event is required absent on every
// cycle before the one the header names. A ">= N" form would pass against a
// controller that took twice as long.
//
//   LOAD HIT    client slot N -> array grant N+4 -> gb_valid_q N+11.
//   MISS        allocate presented N+3 (a miss never enters the array rank);
//               the external read is the MSHR's own, standing one cycle later.
//   FILL        writing B for the cycle the skid head first shows the line's
//               beat 0: descriptor read B, pin query from B+2, install granted
//               B+5, install completes B+12, tag install presented B+12,
//               primary GATHER granted B+13, lanes written B+20.
//   STORE HIT   grant G, taps G+4..G+7, record valid G+8, the next store's
//               grant no earlier than G+5 — the client face's own count, two
//               record slots having taken the write path out of the store's
//               period. The path's backstop is a THIRD store: with both slots
//               held it waits, and a third store is what the WRITE_BUFFER_FULL
//               scenario parks.
//   CHAIN DRAIN one member per BEATS = 4 cycles (the rank adds latency to each
//               drain, not period).
//
// WHICH REVISION THE CONSTANTS WERE DERIVED FROM. Read off `rtl/core/lsu_l1.sv`
// as of the revision that carries THE ARRAY COMMAND RANK — the array's command
// face is `ar_*_q`, the rank's flop outputs, so the arbitration and the operand
// mux run one cycle earlier and `ar_valid_q` stands on the pins the cycle after
// the arbitration resolves. Its D-A..D-H divergence list states LOAD HIT N+11,
// client cadence 6, miss N+3/N+4, store cadence the client face's own, install grant
// B+5, install complete B+12, primary GATHER B+13, lanes B+20, chain drain
// unchanged at one member per BEATS. Every constant below reproduces one of
// those from its parts; none is a measured value.
//
// THE RANK IS ONE CONSTANT, `kRankLat`, and it appears in exactly the three
// places an array operation is launched: a client act, the fill's defer
// verdict, and a drain's candidate. The fill flow therefore carries TWO of its
// cycles end to end where the load hit carries one: the fill chains two array
// operations, the install and the replay.
//
// THE ARRAY'S OCCUPANCY IS PER OPERATION. `l1_data_array` charges the §5.3
// fixed phased walk's beat count N = SUM_p max(1, quarters phase p touches),
// which is a property of the command's own byte offsets and lane mask, so the
// array stub below derives N from `ar_off_q`/`ar_mask_q` exactly as the real
// sibling does (the shared mirror in tb/l1_common/l1_phased_walk.h) rather
// than assuming a count. Every CLIENT COMMAND this file builds carries PACKED
// IDENTITY OFFSETS — lane l names word l, so each phase's eight consecutive
// words are one whole quarter — which puts the array at the floor, N == BEATS,
// and is what keeps every constant below exact. One case deliberately spreads
// its offsets over two quarters per phase to pin the tap run and the record
// launch at N == 8, and it derives its expectations from N rather than from
// the constants.
#include "catch.hpp"

#include "Vlsu_l1.h"
#include "l1_phased_walk.h"
#include "verilated.h"

#include <array>
#include <cstdint>
#include <deque>
#include <string>
#include <vector>

namespace {

// ---------------------------------------------------------------------------
// Geometry, restated from the module header / lsu_pkg defaults rather than
// read back from the DUT: LANES 32, BEAT_LANES 8, LINES 256, LINE_WORDS 32,
// WORD_W 32, ADDR_W 32, LINE_BYTES 128, NUM_MSHRS 4, LINE_BEATS 4.
// ---------------------------------------------------------------------------
constexpr int kLanes = 32;
constexpr int kBeats = 4;              // LANES / BEAT_LANES
constexpr int kBeatLanes = kLanes / kBeats;
constexpr int kLines = 256;
constexpr int kNumMshrs = 4;
constexpr int kLineBeats = 4;
constexpr int kSetW = 8;
constexpr int kBoffW = 7;              // $clog2(LINE_BYTES)
constexpr uint32_t kSetMask = (1u << kSetW) - 1u;
constexpr uint32_t kLineAddrMask = (1u << 25) - 1u;
constexpr uint32_t kTagMask = (1u << 17) - 1u;

constexpr int kOffWords = 7;           // 32 lanes x 7 bits = 224
constexpr int kDataWords = 32;         // the whole payload, 32 lane words
constexpr int kWBeatWords = kBeatLanes;  // one payload BEAT: 8 lane words
constexpr int kMetaWords = 9;          // META_CTL_W = 275 bits
constexpr int kLineDataWords = 32;     // LINE_WORDS * WORD_W = 1024
constexpr int kLineBeWords = 4;        // LINE_WORDS * WORD_W / 8 = 128

// `l1_data_array`'s operation encoding, restated (as the DUT itself restates
// it) — the package layer carries no home for a 2-bit encoding.
constexpr uint8_t kOpGather = 0;
constexpr uint8_t kOpScatter = 1;
constexpr uint8_t kOpFill = 2;

// Attempt outcomes on the client response channel.
constexpr uint8_t kRsnOk = 0;
constexpr uint8_t kRsnPinned = 1;
constexpr uint8_t kRsnStale = 2;

// The published sibling schedules this file is pinned to.
// ---------------------------------------------------------------------------
// THE SCHEDULE CONSTANTS. Every absolute expectation in this file is a
// derivation off the handful below, and off nothing else — no scenario carries
// a bare cycle literal for a DUT event. That is deliberate: the controller's
// path to the array's command port is the shape most likely to move on a
// timing round, and when it does, the whole suite re-derives from TWO edits —
// `kActLat` (the client-slot-relative flows) and `kFillGrant` (the B-relative
// fill flow). A rank added between the disposition and the array port is +1 on
// each of them and on nothing else.
//
// Grant cycles are OBSERVED at the handshake (`ar_valid && !ar_cmd_stall`),
// never assumed from an offset, so a change in when the controller presents
// shows up in the constants rather than silently in the harness.
// GROUP 1 — THE SIBLINGS' OWN SCHEDULES. These belong to the stubbed units, so
// a change to the CONTROLLER does not move them.
// The array's four are written at the FLOOR, N == BEATS, which is where every
// client command in this file puts it (packed identity offsets). The stub
// applies the same shapes at the operation's own N, so a scenario that spreads
// its offsets is held to N + 3 / N + 2 instead.
constexpr int kVerdictLat = 2;                 // tag / pin: presented N -> N+2
constexpr int kArrResult = kBeats + 3;         // out_valid_q at G+N+3
constexpr int kTapFirst = 4;                   // first SCATTER tap at G+4
constexpr int kTapLast = kBeats + 3;           // last SCATTER tap at G+N+3
constexpr int kRegrant = kBeats;               // cmd_stall drops at G+N
constexpr int kWriteEnd = kBeats + 2;          // a writer's last array write
constexpr int kMshrRespLat = 1;                // allocate / entry read -> N+1
constexpr int kMshrFreeLat = 1;                // a release at N frees from N+1

// GROUP 2 — THE CONTROLLER'S CLIENT-SLOT-RELATIVE SCHEDULE, writing N for the
// cycle the slot is presented and accepted. From lsu_l1.sv's "THE LOOKUP
// PIPELINE": N presents the tag lookup and the pin MISS query together, N+2 is
// the verdict, the disposition is REGISTERED, and the act stands from N+3.
// `kActLat` IS THE ONE EDIT POINT for this whole group.
constexpr int kActLat = 3;                              // the act stands at N+3
constexpr int kResponseLag = 1;                         // cmd_done_q trails by 1
constexpr int kStallReportLag = 1;                      // st_stall_q is reg'd
// THE ARRAY COMMAND RANK. `l1_data_array`'s command face is the rank's flop
// outputs ("REGISTERED forward: THE ARRAY COMMAND RANK's flop outputs ... the
// arbitration and the operand mux run one cycle earlier, into this rank"), so
// an arbitration that resolves on cycle C stands on the array's pins at C+1 and
// is granted there. THIS CONSTANT IS THE WHOLE COST OF THE RANK: it appears in
// exactly the three places an array operation is launched — a client act, the
// fill's defer verdict, and a drain's candidate — and nowhere else.
constexpr int kRankLat = 1;
constexpr int kLoadHitGrant = kActLat + kRankLat;       // the act's first grant
constexpr int kLoadHitWb = kLoadHitGrant + kArrResult;  // lanes written
// A miss is NOT an array operation: `ms_alloc_valid` is still driven straight
// off the act rank, so the rank does not move the miss path at all.
constexpr int kMissAlloc = kActLat;                     // allocate presented
constexpr int kMissReadReq = kMissAlloc + kMshrRespLat;    // the MSHR's own read
constexpr int kBounceDone = kVerdictLat + kResponseLag;    // a bounce's response
// A retire's response trails the RETIRING EVENT, which differs by flow: a hit
// retires on its array grant, a miss on its allocate.
constexpr int kHitDone = kLoadHitGrant + kResponseLag;
constexpr int kMissDone = kMissAlloc + kResponseLag;
// The earliest cycle a producer held by `cmd_stall` may re-present: the attempt
// clears `busy_q` at the edge of its retiring cycle.
constexpr int kHitRepresent = kLoadHitGrant + 1;
constexpr int kMissRepresent = kMissAlloc + 1;

// GROUP 3 — THE STORE AND DRAIN CADENCES, relative to an OBSERVED array grant
// G. From lsu_l1.sv's write-through and drain sections: the tap run ends on the
// array's result pulse and the record goes valid the cycle after the last tap;
// TWO record slots hold records from a SCATTER's rank load to the transport's
// accept, so a store's period is the client face's and the write path only
// asserts itself when BOTH slots are held; an entry is released one cycle after
// ITS drain's grant, which is what buys the one-member-per-BEATS chain cadence.
constexpr int kStoreRecordValid = kTapLast + 1;         // record valid at G+8
constexpr int kWthruFreeLag = 1;                        // a slot frees at accept+1
// THE STORE'S CADENCE IS THE CLIENT FACE'S, grant to grant. The successor is
// presented on the earliest cycle `cmd_stall` allows — `kHitRepresent` is
// measured off the SAME presentation as the grant, so it is that many cycles
// past the grant — and then spends the lookup pipeline and the rank, the
// identical count a LOAD hit re-presented on the same cycle would pay. Nothing
// of the record path appears in it.
constexpr int kStoreCadence =
    (kHitRepresent - kLoadHitGrant) + kActLat + kRankLat;
// EVERY drain releases at grant + 1, load and store alike. A STORE drain's
// payload columns are read out of the metadata plane over grant .. grant + 3,
// so the read OUTLIVES the release — which is safe because the plane is
// column-banked per entry and a reallocation's write column strictly trails
// the replay's read column. The uniformity is asserted rather than assumed:
// the chain case below pins the store drain's release against this constant
// alongside both load drains'.
constexpr int kDrainReleaseLag = 1;                     // release at grant + 1
// The replay's payload read window, relative to its own grant: BEATS columns,
// one per cycle, starting on the grant itself.
constexpr int kPayReadWindow = kBeats;                  // grant .. grant+BEATS-1
constexpr int kChainDrainPeriod = kBeats;               // one member per BEATS
// A drained entry's slot is reusable this many cycles after ITS drain's grant.
constexpr int kMshrFreeAfterDrain = kDrainReleaseLag + kMshrFreeLat;
// A chain's next candidate is OFFERED this many cycles after the previous
// member's grant: released at grant+kDrainReleaseLag, the slot is free one
// cycle later, and `l1_mshr` publishes the recomputed candidate one cycle
// behind the file.
constexpr int kSdrainOffer = kMshrFreeAfterDrain + 1;

// ---------------------------------------------------------------------------
// THE FILL FLOW'S CONSTANTS, relative to B — the cycle the skid head first
// shows the line's beat 0. Derived from lsu_l1.sv's fill-FSM section, not
// measured: F_IDLE reads the descriptor at B, F_DESC has the line address at
// B+1 (the MSHR's entry read is +1), F_PIN presents the defer query from B+2
// and its verdict lands on the tag array's N+2 schedule, which is the cycle
// the fill wins arbitration. Everything after it is the array's own published
// schedule plus the rank.
//
// EVERY ONE OF THESE MOVES TOGETHER if the controller's path to the array port
// gains a rank: they are written as derivations off `kFillGrant` and
// `kArrResult` for exactly that reason, so a schedule change is a constant
// edit rather than a hunt through the scenarios.
constexpr int kPinQuery   = 2;                          // F_PIN starts at B+2
// The defer verdict lands on the tag array's N+2 schedule two cycles after the
// query starts; that is the cycle the fill WINS ARBITRATION, and the rank puts
// it on the array's pins one cycle later.
constexpr int kFillDeferOk = kPinQuery + kVerdictLat;   // arbitration resolves
constexpr int kFillGrant  = kFillDeferOk + kRankLat;    // install granted
constexpr int kPinSet     = kFillGrant + 1;             // pin off the reg'd grant
constexpr int kFillDone   = kFillGrant + kArrResult;    // install completes
// The replay wins arbitration on the install's completion cycle (the array's
// own any-writer turnaround point) and the rank costs its cycle on top.
constexpr int kPdrainGrant = kFillDone + kRankLat;
constexpr int kFillLanes  = kPdrainGrant + kArrResult;  // the replay's result
constexpr int kDrainRel   = kPdrainGrant + kDrainReleaseLag;  // release +1
// The cycle a racing same-set command must be PRESENTED for the tag install to
// land strictly inside its attempt window (so its latched verdict goes stale).
constexpr int kStaleRacerAt = kFillDone - 1;

// §5.3.4: ids at and above NUM_MSHRS name copy-engine line buffers.
constexpr uint32_t kCopyId = kNumMshrs;

using Meta = std::array<uint32_t, kMetaWords>;
using LineData = std::array<uint32_t, kLineDataWords>;
using LineBe = std::array<uint32_t, kLineBeWords>;

// One Catch2 assertion per call: a scenario body that checked nothing is then
// visibly different from one that passed, which a bare FAIL-on-failure macro
// cannot show (it reports zero assertions either way).
#define L1C_CHECK(cond, msg)            \
    do {                                \
        const bool l1c_ok = (cond);     \
        if (!l1c_ok) {                  \
            FAIL(msg);                  \
        }                               \
        REQUIRE(l1c_ok);                \
    } while (0)

// ---------------------------------------------------------------------------
// The client command, as the producer's registered slot presents it.
// ---------------------------------------------------------------------------
struct Cmd {
    bool is_store = false;
    uint32_t line = 0;                        // LINE address (25 bits)
    uint8_t size = 2;
    bool sgn = false;
    uint32_t mask = 0xFFFFFFFFu;
    std::array<uint32_t, kOffWords> off{};
    // The store payload, as the producer holds it. It reaches this module ONE
    // EIGHT-LANE BEAT AT A TIME on `cmd_wbeat_q`, so `data` is what the
    // coalescer stub streams rather than anything that stands on a pin whole.
    std::array<uint32_t, kDataWords> data{};
    uint16_t tag = 0;

    uint32_t set() const { return line & kSetMask; }
    uint32_t tag_field() const { return (line >> kSetW) & kTagMask; }
};

// Packs `off[lane]` (a byte offset within the line) into the flat 7-bit-per-
// lane port convention the DUT forwards to the array untouched.
void pack_offsets(std::array<uint32_t, kOffWords>& words,
                  const std::array<uint32_t, kLanes>& off) {
    words.fill(0u);
    constexpr uint32_t kMask = (1u << kBoffW) - 1u;
    for (int l = 0; l < kLanes; l++) {
        const uint32_t v = off[static_cast<size_t>(l)] & kMask;
        const int lo = l * kBoffW;
        const int word = lo / 32;
        const int shift = lo % 32;
        words[static_cast<size_t>(word)] |= v << shift;
        if (shift + kBoffW > 32) {
            words[static_cast<size_t>(word + 1)] |= v >> (32 - shift);
        }
    }
}

// PACKED IDENTITY OFFSETS: lane l names word l of the line. Each phase's eight
// consecutive words are exactly one 32-byte quarter, so the array's phased
// walk costs its floor — N == BEATS — for every command this builder makes,
// which is what keeps the timeline equalities in GROUP 1 above exact. A
// pseudo-random offset field would spread most phases over several quarters
// and give each command an occupancy of its own.
Cmd make_cmd(uint32_t line, bool is_store, uint32_t seed) {
    Cmd c;
    c.is_store = is_store;
    c.line = line & kLineAddrMask;
    c.size = static_cast<uint8_t>(2u);
    c.sgn = (seed & 1u) != 0u;
    c.mask = 0x0F0F0F0Fu ^ (seed * 0x9E3779B9u);
    std::array<uint32_t, kLanes> off{};
    for (int l = 0; l < kLanes; l++) {
        off[static_cast<size_t>(l)] = static_cast<uint32_t>(l) * 4u;
    }
    pack_offsets(c.off, off);
    for (int w = 0; w < kDataWords; w++) {
        c.data[static_cast<size_t>(w)] =
            seed * 0xC2B2AE35u + static_cast<uint32_t>(w) * 0x27D4EB2Fu + 7u;
    }
    c.tag = static_cast<uint16_t>(0x4000u | (seed & 0x3FFFu));
    return c;
}

// A SPREAD command: every phase's eight lanes straddle TWO quarters, so the
// array's walk costs 2 * BEATS = 8 beats instead of the floor's 4, and all 32
// words stay distinct so a word-sized store carries no §5.2 collision. The
// controller must be shape-agnostic across the difference — its record is
// delimited by `ar_tap_last_q` and by nothing else — so this is the stimulus
// that separates "consumes the tap run" from "counts to BEATS".
Cmd make_spread_cmd(uint32_t line, bool is_store, uint32_t seed) {
    Cmd c = make_cmd(line, is_store, seed);
    c.mask = 0xFFFFFFFFu;
    std::array<uint32_t, kLanes> off{};
    for (int l = 0; l < kLanes; l++) {
        const int quarter = ((l / 4) % 2) + 2 * ((l / 8) % 2);
        const int within = (l % 4) + 4 * ((l / 16) % 2);
        off[static_cast<size_t>(l)] =
            static_cast<uint32_t>(quarter * 8 + within) * 4u;
    }
    pack_offsets(c.off, off);
    return c;
}

// ---------------------------------------------------------------------------
// l1_tag_array stub — a real tag/valid array on the published N+2 schedule.
//
// From the sibling header: a lookup accepted at N reads the tag RAM and
// samples the valid bit at the edge ending N (so it sees the state at the
// START of N), the compare runs during N+1, and the verdict publishes at N+2.
// An install commits at the edge of its own presentation cycle and is visible
// to every lookup presented at N+1 or later. `cmd_stall` refuses exactly the
// command presented on a cycle an install targets its set.
// ---------------------------------------------------------------------------
class TagStub {
public:
    struct Pub {
        bool valid = false;
        bool hit = false;
        bool line_valid = false;
        uint32_t rtag = 0;
    };

    std::array<uint32_t, kLines> tag{};
    std::array<bool, kLines> line_valid{};
    Pub st1{};
    Pub pub{};

    // Seeds residency without an install — the sibling's state, not the DUT's.
    void seed_resident(uint32_t line_addr) {
        const uint32_t s = line_addr & kSetMask;
        tag[s] = (line_addr >> kSetW) & kTagMask;
        line_valid[s] = true;
    }

    bool cmd_stall(uint32_t cmd_set, bool ins_valid, uint32_t ins_set) const {
        return ins_valid && (cmd_set == ins_set);
    }

    void edge(bool lu_accept, uint32_t set, uint32_t t, bool ins_valid,
              uint32_t ins_set, uint32_t ins_tag) {
        Pub s0{};
        if (lu_accept) {
            s0.valid = true;
            s0.line_valid = line_valid[set];
            s0.rtag = tag[set];
            s0.hit = line_valid[set] && (tag[set] == (t & kTagMask));
        }
        pub = st1;
        st1 = s0;
        if (ins_valid) {
            tag[ins_set] = ins_tag & kTagMask;
            line_valid[ins_set] = true;
        }
    }
};

// ---------------------------------------------------------------------------
// l1_pin_file stub — the pin vector and its two query ports, both on the same
// N+2 schedule as the tag verdict (that alignment is what makes the LINE_PINNED
// conjunction meet on one cycle). A set or clear presented at N is visible to
// queries presented at N+1 and later; set wins over clear.
// ---------------------------------------------------------------------------
class PinStub {
public:
    struct Pub {
        bool valid = false;
        bool pinned = false;
    };

    std::array<bool, kLines> pinned{};
    Pub lu_s1{}, lu_pub{};
    Pub fl_s1{}, fl_pub{};

    void seed_pin(uint32_t set) { pinned[set & kSetMask] = true; }
    void seed_unpin(uint32_t set) { pinned[set & kSetMask] = false; }

    void edge(bool lu_q, uint32_t lu_set, bool fl_q, uint32_t fl_set,
              bool set_valid, uint32_t set_set, bool clr_valid,
              uint32_t clr_set) {
        Pub lu0{};
        if (lu_q) {
            lu0.valid = true;
            lu0.pinned = pinned[lu_set];
        }
        Pub fl0{};
        if (fl_q) {
            fl0.valid = true;
            fl0.pinned = pinned[fl_set];
        }
        lu_pub = lu_s1;
        lu_s1 = lu0;
        fl_pub = fl_s1;
        fl_s1 = fl0;
        if (clr_valid) {
            pinned[clr_set] = false;
        }
        if (set_valid) {
            pinned[set_set] = true;
        }
    }
};

// ---------------------------------------------------------------------------
// l1_mshr stub — the file, its chains, the receipt and the read-request slot.
//
// From the sibling header: an allocate presented at N commits at the edge of N
// (so the pick and the same-line scan read the state at the START of N) and
// publishes at N+1, with a PRIMARY's external read standing at N+1 too; a
// release presented at N frees its slot from N+1; an entry read at N returns
// at N+1; the drain candidate is recomputed every cycle from the committed
// file and published ONE CYCLE BEHIND it; a line's LAST beat sets the receipt
// from the next cycle; `alloc_full` and `alloc_merge` are combinational and
// unqualified by `alloc_valid_q`.
// ---------------------------------------------------------------------------
struct MshrEntry {
    bool valid = false;
    uint32_t line = 0;
    bool is_store = false;
    bool secondary = false;
    int next = -1;
    Meta meta{};
};

// One eight-lane group of store words — the quantity the payload columns are
// written and read in.
using PayBeat = std::array<uint32_t, kWBeatWords>;

class MshrStub {
public:
    std::array<MshrEntry, kNumMshrs> e{};

    bool alloc_done = false;
    uint8_t alloc_idx = 0;
    bool alloc_secondary = false;

    bool erd_valid = false;
    uint32_t erd_line = 0;
    bool erd_is_store = false;
    bool erd_secondary = false;
    bool erd_chained = false;
    Meta erd_meta{};

    bool drain_valid = false;
    uint8_t drain_idx = 0;
    uint32_t drain_line = 0;
    bool drain_is_store = false;
    bool drain_last = false;
    Meta drain_meta{};

    uint8_t fill_ready = 0;
    uint8_t active = 0;

    bool rd_req_valid = false;
    uint32_t rd_req_addr = 0;
    uint8_t rd_req_id = 0;

    // THE PAYLOAD COLUMNS. Four eight-lane groups per entry, written one per
    // cycle on the narrow face (whose only address is this stub's own
    // registered `alloc_idx`, so a burst belongs to the LAST allocate) and read
    // one per cycle, combinationally, at whatever {index, column} the
    // controller presents. `written` is tracked so a column nothing ever wrote
    // is never compared.
    std::array<std::array<PayBeat, kBeats>, kNumMshrs> pay{};
    std::array<std::array<bool, kBeats>, kNumMshrs> pay_written{};

    PayBeat pay_read(int idx, int col) const {
        return pay[static_cast<size_t>(idx)][static_cast<size_t>(col)];
    }

    bool full() const {
        for (const auto& x : e) {
            if (!x.valid) {
                return false;
            }
        }
        return true;
    }

    bool merge(uint32_t line) const {
        for (const auto& x : e) {
            if (x.valid && x.line == line) {
                return true;
            }
        }
        return false;
    }

    // The lowest-index secondary that heads its chain: valid, secondary, and
    // no VALID entry points at it (the sibling derives the head rather than
    // storing a pointer).
    int candidate() const {
        for (int i = 0; i < kNumMshrs; i++) {
            if (!e[static_cast<size_t>(i)].valid ||
                !e[static_cast<size_t>(i)].secondary) {
                continue;
            }
            bool pointed = false;
            for (int j = 0; j < kNumMshrs; j++) {
                if (e[static_cast<size_t>(j)].valid &&
                    e[static_cast<size_t>(j)].next == i) {
                    pointed = true;
                }
            }
            if (!pointed) {
                return i;
            }
        }
        return -1;
    }

    void edge(bool a, uint32_t aline, bool astore, const Meta& ameta, bool rel,
              int relidx, bool erdreq, int erdidx, bool beat, int beatid,
              int beatidx, bool paywr, int paycol, const PayBeat& paydata) {
        // The payload write face carries no index: it lands wherever
        // `alloc_idx` is pointing at the START of this cycle.
        if (paywr) {
            const size_t e = static_cast<size_t>(alloc_idx);
            const size_t c = static_cast<size_t>(paycol);
            pay[e][c] = paydata;
            pay_written[e][c] = true;
        }
        // Everything a consumer reads next cycle resolves against the file as
        // it stands at the START of this cycle.
        const int cand = candidate();
        MshrEntry cand_rec{};
        if (cand >= 0) {
            cand_rec = e[static_cast<size_t>(cand)];
        }

        MshrEntry erd_rec{};
        if (erdreq) {
            erd_rec = e[static_cast<size_t>(erdidx)];
        }

        int aidx = -1;
        int tail = -1;
        bool asec = false;
        if (a) {
            for (int i = 0; i < kNumMshrs; i++) {
                if (!e[static_cast<size_t>(i)].valid) {
                    aidx = i;
                    break;
                }
            }
            for (int i = 0; i < kNumMshrs; i++) {
                if (e[static_cast<size_t>(i)].valid &&
                    e[static_cast<size_t>(i)].line == aline &&
                    e[static_cast<size_t>(i)].next < 0) {
                    tail = i;
                }
            }
            asec = merge(aline);
        }

        if (rel) {
            e[static_cast<size_t>(relidx)].valid = false;
            fill_ready = static_cast<uint8_t>(fill_ready &
                                              ~(1u << static_cast<unsigned>(relidx)));
        }
        if (a && aidx >= 0) {
            MshrEntry& n = e[static_cast<size_t>(aidx)];
            n = MshrEntry{};
            n.valid = true;
            n.line = aline;
            n.is_store = astore;
            n.secondary = asec;
            n.next = -1;
            n.meta = ameta;
            if (asec && tail >= 0) {
                e[static_cast<size_t>(tail)].next = aidx;
            }
        }
        if (beat && beatid < kNumMshrs && beatidx == kLineBeats - 1) {
            fill_ready = static_cast<uint8_t>(fill_ready |
                                              (1u << static_cast<unsigned>(beatid)));
        }

        alloc_done = a && (aidx >= 0);
        if (alloc_done) {
            alloc_idx = static_cast<uint8_t>(aidx);
            alloc_secondary = asec;
        }
        rd_req_valid = alloc_done && !asec;
        if (rd_req_valid) {
            rd_req_addr = aline << kBoffW;
            rd_req_id = static_cast<uint8_t>(aidx);
        }

        erd_valid = erdreq;
        if (erdreq) {
            erd_line = erd_rec.line;
            erd_is_store = erd_rec.is_store;
            erd_secondary = erd_rec.secondary;
            erd_chained = erd_rec.next >= 0;
            erd_meta = erd_rec.meta;
        }

        drain_valid = cand >= 0;
        if (cand >= 0) {
            drain_idx = static_cast<uint8_t>(cand);
            drain_line = cand_rec.line;
            drain_is_store = cand_rec.is_store;
            drain_last = cand_rec.next < 0;
            drain_meta = cand_rec.meta;
        }

        uint8_t act = 0;
        for (int i = 0; i < kNumMshrs; i++) {
            if (e[static_cast<size_t>(i)].valid) {
                act = static_cast<uint8_t>(act | (1u << static_cast<unsigned>(i)));
            }
        }
        active = act;
    }
};

// ---------------------------------------------------------------------------
// l1_fill_skid stub — a show-ahead beat queue. A push at T is the head at T+1;
// a pop at T presents the next entry at T+1.
// ---------------------------------------------------------------------------
class SkidStub {
public:
    struct Ent {
        uint8_t idx = 0;
        uint8_t beat = 0;
    };
    std::deque<Ent> q;

    bool head_valid() const { return !q.empty(); }
    uint8_t head_idx() const { return q.empty() ? 0u : q.front().idx; }
    uint8_t head_beat() const { return q.empty() ? 0u : q.front().beat; }

    void edge(bool push, uint8_t idx, uint8_t beat, bool pop) {
        if (pop && !q.empty()) {
            q.pop_front();
        }
        if (push) {
            q.push_back(Ent{idx, beat});
        }
    }
};

// ---------------------------------------------------------------------------
// l1_data_array stub — the one command port, its grant rule and its published
// result / tap schedule.
//
// From the sibling header: `cmd_stall` is the busy term (a grant at G refuses
// G+1 .. G+N-1 and drops at G+N) plus the write-turnaround term (while a
// WRITER — SCATTER or FILL — occupies its select / FABRIC-A / compose stages,
// G+1 .. G+N+2, a GATHER to that writer's row is refused). `out_valid_q`
// pulses at G+N+3 for all three operations; a SCATTER's compose tap pulses at
// G+4 .. G+N+3, with `tap_last` coincident with the last of them; a FILL pops
// one skid beat per compose cycle, at G+3 .. G+N+2.
//
// N IS DERIVED, NOT ASSUMED. It is the §5.3 phased walk's beat count over the
// command's OWN offsets and lane mask (identity presence for a FILL, which is
// therefore always BEATS beats) — the same mirror the array's own testbench
// uses. That is what lets this file hold a spread-offset store to its longer
// tap run while every identity-offset command keeps the floor's constants,
// and it is what makes the stub model the CONTROLLER'S contract with the real
// sibling rather than one shape of it.
// ---------------------------------------------------------------------------
class ArrayStub {
public:
    struct Op {
        int64_t grant = 0;
        uint8_t op = 0;
        uint32_t row = 0;
        int n = kBeats;
    };

    std::vector<Op> live;
    // Every grant this stub has ever taken, so a scenario can ask what walk
    // length the operation granted on cycle C ran at long after it retired.
    std::vector<Op> history;
    int64_t last_grant = -1000;
    int last_n = kBeats;

    // The walk length of the command presented on the array's pins.
    static int beats_of(const uint32_t* off_words, uint32_t mask, uint8_t op) {
        const std::array<uint32_t, kLanes> off =
            l1walk::unpack_offsets(off_words);
        return l1walk::phased_beats(off, mask, kBeatLanes, true,
                                    op == kOpFill);
    }

    // The walk length of the operation granted on `grant`, or 0 if this stub
    // never granted one there.
    int beats_at(int64_t grant) const {
        for (const Op& o : history) {
            if (o.grant == grant) return o.n;
        }
        return 0;
    }

    // Registered outputs for the current cycle.
    bool out_valid = false;
    uint8_t out_op = 0;
    bool tap_valid = false;
    bool tap_last = false;
    LineData tap_data{};
    LineBe tap_be{};

    // A per-beat tap pattern: beat b of an N-beat run owns the line words w
    // with w % N == b, so the run's beats OR-merge into a fully populated
    // record whatever N is, and a dropped beat leaves a hole a byte-enable
    // compare finds.
    static uint32_t tap_word(int64_t grant, int n, int beat, int w) {
        if ((w % n) != beat) {
            return 0u;
        }
        return static_cast<uint32_t>(
                   (static_cast<uint64_t>(grant) * 2654435761ull) ^
                   (static_cast<uint64_t>(w) * 0x9E3779B9ull) ^ 0xA5A5A5A5ull) |
               1u;
    }
    static uint32_t tap_be_word(int n, int beat, int i) {
        uint32_t v = 0;
        for (int k = 0; k < 8; k++) {
            const int w = i * 8 + k;
            if ((w % n) == beat) {
                v |= 0xFu << (k * 4);
            }
        }
        return v;
    }
    static LineData expect_data(int64_t grant, int n) {
        LineData d{};
        for (int w = 0; w < kLineDataWords; w++) {
            d[static_cast<size_t>(w)] = tap_word(grant, n, w % n, w);
        }
        return d;
    }
    static LineBe expect_be() {
        LineBe b{};
        for (int i = 0; i < kLineBeWords; i++) {
            b[static_cast<size_t>(i)] = 0xFFFFFFFFu;
        }
        return b;
    }

    bool cmd_stall(int64_t cycle, uint8_t op, uint32_t row) const {
        const int64_t d = cycle - last_grant;
        if (d >= 1 && d <= last_n - 1) {
            return true;
        }
        if (op == kOpGather) {
            for (const Op& o : live) {
                if (o.op == kOpGather) {
                    continue;
                }
                const int64_t k = cycle - o.grant;
                if (k >= 1 && k <= o.n + 2 && o.row == row) {
                    return true;
                }
            }
        }
        return false;
    }

    // True on the cycles a granted FILL writes its beats, which is also when it
    // pops the skid head.
    bool fill_pops(int64_t cycle) const {
        for (const Op& o : live) {
            if (o.op != kOpFill) {
                continue;
            }
            const int64_t k = cycle - o.grant;
            if (k >= 3 && k <= o.n + 2) {
                return true;
            }
        }
        return false;
    }

    void edge(int64_t cycle, bool grant, uint8_t op, uint32_t row, int n) {
        if (grant) {
            live.push_back(Op{cycle, op, row, n});
            history.push_back(Op{cycle, op, row, n});
            last_grant = cycle;
            last_n = n;
        }
        const int64_t next = cycle + 1;
        out_valid = false;
        tap_valid = false;
        tap_last = false;
        tap_data.fill(0);
        tap_be.fill(0);
        for (const Op& o : live) {
            const int64_t k = next - o.grant;
            if (k == o.n + 3) {
                out_valid = true;
                out_op = o.op;
            }
            if (o.op == kOpScatter && k >= kTapFirst && k <= o.n + 3) {
                tap_valid = true;
                tap_last = (k == o.n + 3);
                const int beat = static_cast<int>(k - kTapFirst);
                for (int w = 0; w < kLineDataWords; w++) {
                    tap_data[static_cast<size_t>(w)] =
                        tap_word(o.grant, o.n, beat, w);
                }
                for (int i = 0; i < kLineBeWords; i++) {
                    tap_be[static_cast<size_t>(i)] = tap_be_word(o.n, beat, i);
                }
            }
        }
        std::vector<Op> keep;
        for (const Op& o : live) {
            if (next - o.grant <= o.n + 3) {
                keep.push_back(o);
            }
        }
        live.swap(keep);
    }
};

// ---------------------------------------------------------------------------
// lsu_mem_cluster stub — the response-metadata head with its pop, and the
// write slot's combinational stall.
// ---------------------------------------------------------------------------
class RespStub {
public:
    struct Ent {
        uint8_t id = 0;
        uint32_t addr = 0;
    };
    std::deque<Ent> q;

    bool valid() const { return !q.empty(); }
    uint8_t id() const { return q.empty() ? 0u : q.front().id; }
    uint32_t addr() const { return q.empty() ? 0u : q.front().addr; }

    void edge(bool pop) {
        if (pop && !q.empty()) {
            q.pop_front();
        }
    }
};

// ---------------------------------------------------------------------------
// The harness
// ---------------------------------------------------------------------------
class Unit {
public:
    Vlsu_l1 dut;
    TagStub tag;
    PinStub pin;
    MshrStub mshr;
    SkidStub skid;
    ArrayStub array;
    RespStub resp;

    bool wr_stall = false;
    std::deque<std::pair<int, int>> beat_sched;   // (mshr index, beat index)
    int64_t cycle = 0;

    // What the DUT presented on the cycle just settled, captured before the
    // edge so the stubs consume exactly the cycle's own values.
    bool last_grant = false;
    uint8_t last_grant_op = 0;

    // ---- THE CLIENT PAYLOAD BEAT BUS, from the producer's side -------------
    // `cmd_wbeat_q` carries beat 0 while a command is presented; the DUT's
    // `cmd_dtake` pulse starts the walk, and beat p then stands during
    // dtake + p. The walk deliberately outlives the attempt, so it is held
    // independently of whether a command is still being driven.
    // THE PIN OUTLIVES `cmd_valid_q`. §5.3.3's producer drops valid at
    // acceptance + 1 but HOLDS every data field until the outcome, and a store
    // hit's grant — the cycle this module reads the pin — is inside that
    // window. So the harness holds the last driven command's beat 0 standing
    // until a walk consumes it or a new command replaces it, exactly as the
    // coalescer's own registers do; only the cycles before any command has
    // ever been driven carry the poison pattern.
    bool cmd_pay_valid = false;
    std::array<uint32_t, kDataWords> cmd_data{};
    std::array<uint32_t, kDataWords> cwalk_data{};
    int cwalk_beat = -1;                 // -1 = no walk in flight
    std::vector<int64_t> dtake_cycles;

    // ---- per-cycle logs, indexed by cycle ----------------------------------
    // The array's payload beat pin and the MSHR's payload read address, both
    // recorded every settled cycle so a scenario can pin a whole four-cycle
    // stream after the fact instead of interleaving checks with the run.
    std::vector<std::array<uint32_t, kWBeatWords>> ar_pay_log;
    std::vector<int> pay_rd_idx_log;
    // The MSHR payload column write face, per cycle.
    struct PayWrRec {
        bool valid = false;
        int col = 0;
        std::array<uint32_t, kWBeatWords> data{};
    };
    std::vector<PayWrRec> pay_wr_log;
    // Every cycle the DUT presented an MSHR release, with the index.
    std::vector<std::pair<int64_t, int>> rel_log;

    Unit() {
        clear_cmd();
        drive_stub_outputs();
        dut.clk = 0;
        dut.rst_n = 0;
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

    void clear_cmd() {
        dut.cmd_valid_q = 0;
        dut.cmd_is_store_q = 0;
        dut.cmd_line_addr_q = 0;
        dut.cmd_line_addr_lo_q = 0;
        dut.cmd_line_addr_hi_q = 0;
        dut.cmd_line_sel_q = 0;
        dut.cmd_size_q = 0;
        dut.cmd_signed_q = 0;
        dut.cmd_mask_q = 0;
        for (int w = 0; w < kOffWords; w++) {
            dut.cmd_off_q[w] = 0;
        }
        dut.cmd_tag_q = 0;
        drive_cmd_wbeat();
    }

    void drive_cmd(const Cmd& c) {
        dut.cmd_valid_q = 1;
        dut.cmd_is_store_q = c.is_store ? 1 : 0;
        dut.cmd_line_addr_q = c.line & kLineAddrMask;
        // The unmuxed pair carries the one line on both slots; seat = slot 0.
        dut.cmd_line_addr_lo_q = c.line & kLineAddrMask;
        dut.cmd_line_addr_hi_q = c.line & kLineAddrMask;
        dut.cmd_line_sel_q = 0;
        dut.cmd_size_q = c.size;
        dut.cmd_signed_q = c.sgn ? 1 : 0;
        dut.cmd_mask_q = c.mask;
        for (int w = 0; w < kOffWords; w++) {
            dut.cmd_off_q[w] = c.off[static_cast<size_t>(w)];
        }
        cmd_data = c.data;
        cmd_pay_valid = true;
        dut.cmd_tag_q = c.tag;
        drive_cmd_wbeat();
    }

    // The pin, as a pure function of the walk's state and the DUT's pulse.
    // Before any command has been driven it carries a POISON pattern, so a
    // controller that sampled it out of nowhere moves something recognizably
    // wrong rather than a plausible zero.
    void drive_cmd_wbeat() {
        int b = cwalk_beat;
        if (dut.cmd_dtake != 0 && b < 0) {
            b = 0;
        }
        for (int i = 0; i < kWBeatWords; i++) {
            uint32_t word = 0xB0A70000u ^ static_cast<uint32_t>(i);
            if (b >= 1) {
                word = cwalk_data[static_cast<size_t>(b * kBeatLanes + i)];
            } else if (cmd_pay_valid) {
                word = cmd_data[static_cast<size_t>(i)];
            }
            dut.cmd_wbeat_q[i] = word;
        }
    }

    // Schedules a line's LINE_BEATS beats on the next LINE_BEATS cycles the
    // harness commits. The skid's show-ahead means the head shows beat 0 one
    // cycle after the first beat is presented; the MSHR's receipt lands one
    // cycle after the last.
    void deliver_line(int idx) {
        for (int b = 0; b < kLineBeats; b++) {
            beat_sched.emplace_back(idx, b);
        }
    }

    void drive_stub_outputs() {
        dut.tg_lu_valid_q = tag.pub.valid ? 1 : 0;
        dut.tg_lu_hit_q = tag.pub.hit ? 1 : 0;
        dut.tg_lu_line_valid_q = tag.pub.line_valid ? 1 : 0;
        dut.tg_lu_rtag_q = tag.pub.rtag;

        dut.pin_lu_valid_q = pin.lu_pub.valid ? 1 : 0;
        dut.pin_lu_pinned_q = pin.lu_pub.pinned ? 1 : 0;
        dut.pin_fl_valid_q = pin.fl_pub.valid ? 1 : 0;
        dut.pin_fl_pinned_q = pin.fl_pub.pinned ? 1 : 0;

        dut.ms_alloc_done_q = mshr.alloc_done ? 1 : 0;
        dut.ms_alloc_idx_q = mshr.alloc_idx;
        dut.ms_alloc_secondary_q = mshr.alloc_secondary ? 1 : 0;
        dut.ms_erd_valid_q = mshr.erd_valid ? 1 : 0;
        dut.ms_erd_line_addr_q = mshr.erd_line;
        dut.ms_erd_is_store_q = mshr.erd_is_store ? 1 : 0;
        dut.ms_erd_secondary_q = mshr.erd_secondary ? 1 : 0;
        dut.ms_erd_chained_q = mshr.erd_chained ? 1 : 0;
        for (int w = 0; w < kMetaWords; w++) {
            dut.ms_erd_meta_q[w] = mshr.erd_meta[static_cast<size_t>(w)];
        }
        dut.ms_drain_valid_q = mshr.drain_valid ? 1 : 0;
        dut.ms_drain_idx_q = mshr.drain_idx;
        dut.ms_drain_line_addr_q = mshr.drain_line;
        dut.ms_drain_is_store_q = mshr.drain_is_store ? 1 : 0;
        dut.ms_drain_last_q = mshr.drain_last ? 1 : 0;
        for (int w = 0; w < kMetaWords; w++) {
            dut.ms_drain_meta_q[w] = mshr.drain_meta[static_cast<size_t>(w)];
        }
        dut.ms_fill_ready_q = mshr.fill_ready;
        dut.ms_active_q = mshr.active;

        dut.ar_out_valid_q = array.out_valid ? 1 : 0;
        dut.ar_out_op_q = array.out_op;
        dut.ar_tap_valid_q = array.tap_valid ? 1 : 0;
        dut.ar_tap_last_q = array.tap_last ? 1 : 0;
        for (int w = 0; w < kLineDataWords; w++) {
            dut.ar_tap_data_q[w] = array.tap_data[static_cast<size_t>(w)];
        }
        for (int w = 0; w < kLineBeWords; w++) {
            dut.ar_tap_be_q[w] = array.tap_be[static_cast<size_t>(w)];
        }

        dut.sk_head_valid_q = skid.head_valid() ? 1 : 0;
        dut.sk_head_idx_q = skid.head_idx();
        dut.sk_head_beat_q = skid.head_beat();

        dut.mem_rd_resp_valid_q = resp.valid() ? 1 : 0;
        dut.mem_rd_resp_id_q = resp.id();
        dut.mem_rd_resp_addr_q = resp.addr();
    }

    // Settles the cycle: the DUT's combinational face outputs resolve, then the
    // four combinational-backward wires resolve against them, iterated until
    // stable. No backward wire feeds the forward term it qualifies (the module
    // header's structural rule), so this converges immediately.
    void settle() {
        dut.clk = 0;
        for (int i = 0; i < 4; i++) {
            dut.eval();
            dut.tg_cmd_stall = tag.cmd_stall(dut.tg_cmd_set, dut.tg_ins_valid != 0,
                                             dut.tg_ins_set)
                                   ? 1
                                   : 0;
            dut.ms_alloc_full = mshr.full() ? 1 : 0;
            dut.ms_alloc_merge = mshr.merge(dut.ms_alloc_line_addr) ? 1 : 0;
            dut.ar_cmd_stall =
                array.cmd_stall(cycle, dut.ar_op_q, dut.ar_row_q) ? 1 : 0;
            dut.mem_wr_req_stall = wr_stall ? 1 : 0;
            // The MSHR's payload read: COMBINATIONAL forward off a registered
            // address, exactly as `prim_ram_mlab` publishes it.
            {
                const PayBeat r =
                    mshr.pay_read(static_cast<int>(dut.ms_pay_rd_idx),
                                  static_cast<int>(dut.ms_pay_rd_beat));
                for (int w = 0; w < kWBeatWords; w++) {
                    dut.ms_pay_rd_data[w] = r[static_cast<size_t>(w)];
                }
            }
            // The client's payload pin depends on `cmd_dtake`, which the DUT
            // drives combinationally backward — so it resolves in this same
            // fixpoint rather than a cycle later.
            drive_cmd_wbeat();
            dut.eval();
        }
    }

    // True if the array grants the presented command this cycle.
    bool granted() const { return dut.ar_valid_q != 0 && dut.ar_cmd_stall == 0; }
    bool lu_accepted() const {
        return dut.tg_cmd_valid != 0 && dut.tg_cmd_stall == 0;
    }

    void commit() {
        // Capture everything the DUT presented on THIS cycle.
        const bool lu_acc = lu_accepted();
        const uint32_t lu_set = dut.tg_cmd_set;
        const uint32_t lu_tag = dut.tg_cmd_tag;
        const bool ins = dut.tg_ins_valid != 0;
        const uint32_t ins_set = dut.tg_ins_set;
        const uint32_t ins_tag = dut.tg_ins_tag;

        const bool pin_lu_q = dut.pin_lu_q_valid != 0;
        const uint32_t pin_lu_set = dut.pin_lu_q_set;
        const bool pin_fl_q = dut.pin_fl_q_valid != 0;
        const uint32_t pin_fl_set = dut.pin_fl_q_set;
        const bool pin_set = dut.pin_set_valid_q != 0;
        const uint32_t pin_set_set = dut.pin_set_set_q;
        const bool pin_clr = dut.pin_clr_valid_q != 0;
        const uint32_t pin_clr_set = dut.pin_clr_set_q;

        const bool alloc = dut.ms_alloc_valid != 0;
        const uint32_t alloc_line = dut.ms_alloc_line_addr;
        const bool alloc_store = dut.ms_alloc_is_store != 0;
        Meta alloc_meta{};
        for (int w = 0; w < kMetaWords; w++) {
            alloc_meta[static_cast<size_t>(w)] = dut.ms_alloc_meta[w];
        }
        const bool rel = dut.ms_rel_valid_q != 0;
        const int rel_idx = static_cast<int>(dut.ms_rel_idx_q);
        if (rel) {
            rel_log.emplace_back(cycle, rel_idx);
        }
        // The MSHR's payload column write face.
        const bool pay_wr = dut.ms_pay_wr_valid_q != 0;
        const int pay_wr_col = static_cast<int>(dut.ms_pay_wr_beat_q);
        PayBeat pay_wr_data{};
        for (int w = 0; w < kWBeatWords; w++) {
            pay_wr_data[static_cast<size_t>(w)] = dut.ms_pay_wr_data_q[w];
        }
        // The array's payload beat pin and the payload read address, logged
        // per cycle so a whole four-beat stream can be pinned after the run.
        {
            std::array<uint32_t, kWBeatWords> beat{};
            for (int w = 0; w < kWBeatWords; w++) {
                beat[static_cast<size_t>(w)] = dut.ar_payload_beat_q[w];
            }
            while (static_cast<int64_t>(ar_pay_log.size()) < cycle) {
                ar_pay_log.push_back({});
                pay_rd_idx_log.push_back(-1);
                pay_wr_log.push_back(PayWrRec{});
            }
            ar_pay_log.push_back(beat);
            pay_rd_idx_log.push_back(static_cast<int>(dut.ms_pay_rd_idx));
            PayWrRec rec;
            rec.valid = pay_wr;
            rec.col = pay_wr_col;
            rec.data = pay_wr_data;
            pay_wr_log.push_back(rec);
        }
        if (dut.cmd_dtake != 0) {
            dtake_cycles.push_back(cycle);
        }
        const bool erd = dut.ms_erd_req_valid != 0;
        const int erd_idx = static_cast<int>(dut.ms_erd_req_idx);

        const bool grant = granted();
        const uint8_t grant_op = dut.ar_op_q;
        const uint32_t grant_row = dut.ar_row_q;
        // The array charges the walk its OWN command wires describe, so the
        // stub reads them off the pins the same cycle the grant is taken.
        const int grant_n =
            ArrayStub::beats_of(&dut.ar_off_q[0], dut.ar_mask_q, grant_op);

        const bool pop = dut.mem_rd_resp_pop != 0;
        const bool skid_pop = array.fill_pops(cycle);

        bool beat = false;
        int beat_id = 0;
        int beat_idx = 0;
        if (!beat_sched.empty()) {
            beat = true;
            beat_id = beat_sched.front().first;
            beat_idx = beat_sched.front().second;
            beat_sched.pop_front();
        }

        last_grant = grant;
        last_grant_op = grant_op;
        const bool dtake_now = dut.cmd_dtake != 0;

        dut.clk = 1;
        dut.eval();
        cycle++;

        tag.edge(lu_acc, lu_set, lu_tag, ins, ins_set, ins_tag);
        pin.edge(pin_lu_q, pin_lu_set, pin_fl_q, pin_fl_set, pin_set, pin_set_set,
                 pin_clr, pin_clr_set);
        mshr.edge(alloc, alloc_line, alloc_store, alloc_meta, rel, rel_idx, erd,
                  erd_idx, beat, beat_id, beat_idx, pay_wr, pay_wr_col,
                  pay_wr_data);
        // THE CLIENT WALK. A pulse arms it and beat p then stands during
        // pulse + p; nothing re-arms it mid-walk (the producer's own input
        // contract, asserted here rather than assumed).
        if (dtake_now) {
            L1C_CHECK(cwalk_beat < 0,
                      "cmd_dtake pulsed inside an active payload walk (cycle "
                          << (cycle - 1) << ")");
            cwalk_data = cmd_data;
            cwalk_beat = 1;
        } else if (cwalk_beat >= 1) {
            cwalk_beat++;
            if (cwalk_beat >= kBeats) {
                cwalk_beat = -1;
            }
        }
        skid.edge(beat, static_cast<uint8_t>(beat_id),
                  static_cast<uint8_t>(beat_idx), skid_pop);
        array.edge(cycle - 1, grant, grant_op, grant_row, grant_n);
        resp.edge(pop);

        drive_stub_outputs();
        drive_cmd_wbeat();
    }

    // The array's payload beat pin as it stood on cycle `c`.
    std::array<uint32_t, kWBeatWords> ar_pay_at(int64_t c) const {
        if (c < 0 || c >= static_cast<int64_t>(ar_pay_log.size())) {
            return {};
        }
        return ar_pay_log[static_cast<size_t>(c)];
    }
};

std::string at(int64_t c) { return " (cycle " + std::to_string(c) + ")"; }

// Every sibling face quiet: the negative-space workhorse for the memoryless
// rule and for reset.
void check_quiet(Unit& u, const std::string& label) {
    L1C_CHECK(u.dut.ar_valid_q == 0, label << ": ar_valid asserted");
    L1C_CHECK(u.dut.ms_alloc_valid == 0, label << ": ms_alloc_valid asserted");
    L1C_CHECK(u.dut.ms_rel_valid_q == 0, label << ": ms_rel_valid_q asserted");
    L1C_CHECK(u.dut.ms_erd_req_valid == 0,
              label << ": ms_erd_req_valid asserted");
    L1C_CHECK(u.dut.tg_ins_valid == 0, label << ": tg_ins_valid asserted");
    L1C_CHECK(u.dut.pin_set_valid_q == 0, label << ": pin_set_valid_q asserted");
    L1C_CHECK(u.dut.pin_clr_valid_q == 0, label << ": pin_clr_valid_q asserted");
    L1C_CHECK(u.dut.pin_fl_q_valid == 0, label << ": pin_fl_q_valid asserted");
    L1C_CHECK(u.dut.mem_wr_req_valid_q == 0,
              label << ": mem_wr_req_valid_q asserted");
    L1C_CHECK(u.dut.cmd_done_q == 0, label << ": cmd_done_q pulsed");
    L1C_CHECK(u.dut.gb_valid_q == 0, label << ": gb_valid_q asserted");
}

void check_reset_quiet(Unit& u, const std::string& label) {
    check_quiet(u, label);
    L1C_CHECK(u.dut.tg_cmd_valid == 0, label << ": tg_cmd_valid asserted");
    L1C_CHECK(u.dut.pin_lu_q_valid == 0, label << ": pin_lu_q_valid asserted");
    L1C_CHECK(u.dut.mem_rd_resp_pop == 0, label << ": mem_rd_resp_pop asserted");
    L1C_CHECK(u.dut.cmd_retry_q == 0, label << ": cmd_retry_q asserted");
    L1C_CHECK(u.dut.cmd_stall == 0, label << ": cmd_stall asserted");
    L1C_CHECK(u.dut.st_stall_q == 0, label << ": st_stall_q nonzero");
}

// Checks the array command carries the metadata the MSHR handed back, which is
// the DUT's own pack (at the allocate) / unpack (at the drain) round trip.
void check_replay_operands(Unit& u, const Cmd& c, const std::string& label) {
    L1C_CHECK(u.dut.ar_mask_q == c.mask, label << ": ar_mask mismatch");
    L1C_CHECK(u.dut.ar_tag_q == c.tag, label << ": ar_tag mismatch");
    L1C_CHECK(u.dut.ar_size_q == c.size, label << ": ar_size mismatch");
    L1C_CHECK((u.dut.ar_signed_q != 0) == c.sgn, label << ": ar_signed mismatch");
    bool off_ok = true;
    for (int w = 0; w < kOffWords; w++) {
        off_ok = off_ok && (u.dut.ar_off_q[w] == c.off[static_cast<size_t>(w)]);
    }
    L1C_CHECK(off_ok, label << ": ar_off mismatch");
}

// THE PAYLOAD DOES NOT CROSS THE RANK, so it is not a field to compare at the
// grant: it is a four-cycle STREAM, beat p standing on `ar_payload_beat_q`
// during grant + p. This is the check for it, run after the scenario's loop
// has advanced past the whole window.
//
// It is the load-bearing half of the reshape. A controller that presented the
// four beats in the wrong order, one cycle late, or from the wrong source
// (the client pin for a drain, or a stale MSHR column for a client store)
// fails here, and nothing else in this file would notice — the array stub has
// no payload model, and the functional result never passes through this
// module at all.
void check_payload_stream(Unit& u, const Cmd& c, int64_t g,
                          const std::string& label) {
    L1C_CHECK(static_cast<int64_t>(u.ar_pay_log.size()) > g + kBeats - 1,
              label << ": the scenario ended before the payload stream for the "
                       "grant at cycle "
                    << g << " could be observed");
    for (int p = 0; p < kBeats; p++) {
        const auto got = u.ar_pay_at(g + p);
        for (int i = 0; i < kWBeatWords; i++) {
            const uint32_t want =
                c.data[static_cast<size_t>(p * kBeatLanes + i)];
            L1C_CHECK(got[static_cast<size_t>(i)] == want,
                      label << ": payload beat " << p << " lane " << i
                            << " stood as " << got[static_cast<size_t>(i)]
                            << " on cycle " << (g + p) << ", want " << want
                            << " — beat p must stand during grant + p");
        }
    }
}

// The payload columns of a chained store secondary, as the controller must
// present them: one column per cycle over the four cycles AFTER the allocate,
// in ascending order, and nowhere else.
void check_pay_write_burst(Unit& u, const Cmd& c, int64_t alloc_cycle,
                           const std::string& label) {
    for (int p = 0; p < kBeats; p++) {
        const int64_t at_cycle = alloc_cycle + 1 + p;
        L1C_CHECK(static_cast<size_t>(at_cycle) < u.pay_wr_log.size(),
                  label << ": the scenario ended before column " << p
                        << " could be observed");
        const auto& rec = u.pay_wr_log[static_cast<size_t>(at_cycle)];
        L1C_CHECK(rec.valid,
                  label << ": no payload column was presented on cycle "
                        << at_cycle << " (allocate + " << (p + 1) << ")");
        L1C_CHECK(rec.col == p,
                  label << ": the column presented on cycle " << at_cycle
                        << " was " << rec.col << ", want " << p
                        << " — the burst runs in ascending order");
        for (int i = 0; i < kWBeatWords; i++) {
            const uint32_t want =
                c.data[static_cast<size_t>(p * kBeatLanes + i)];
            L1C_CHECK(rec.data[static_cast<size_t>(i)] == want,
                      label << ": payload column " << p << " lane " << i
                            << " was " << rec.data[static_cast<size_t>(i)]
                            << ", want " << want);
        }
    }
    // NEGATIVE SPACE: the burst is exactly four columns. A fifth would land in
    // whatever entry the next allocate takes.
    const int64_t after = alloc_cycle + 1 + kBeats;
    if (static_cast<size_t>(after) < u.pay_wr_log.size()) {
        L1C_CHECK(!u.pay_wr_log[static_cast<size_t>(after)].valid,
                  label << ": a fifth payload column was presented on cycle "
                        << after);
    }
}

// The record must be the byte-enable-qualified merge of the WHOLE tap run,
// however many beats that run was: the controller carries no beat count of its
// own and delimits the record with `ar_tap_last_q` alone.
void check_write_record(Unit& u, int64_t grant, uint32_t line,
                        const std::string& label) {
    const int n = u.array.beats_at(grant);
    L1C_CHECK(n > 0,
              label << ": no array grant was taken on cycle " << grant
                    << ", so there is no tap run to compare the record to");
    const LineData want_d = ArrayStub::expect_data(grant, n);
    const LineBe want_b = ArrayStub::expect_be();
    bool d_ok = true;
    for (int w = 0; w < kLineDataWords; w++) {
        d_ok = d_ok &&
               (u.dut.mem_wr_req_data_q[w] == want_d[static_cast<size_t>(w)]);
    }
    L1C_CHECK(d_ok, label << ": the write record's data is not the OR of the "
                          << n << " compose taps");
    bool b_ok = true;
    for (int w = 0; w < kLineBeWords; w++) {
        b_ok =
            b_ok && (u.dut.mem_wr_req_be_q[w] == want_b[static_cast<size_t>(w)]);
    }
    L1C_CHECK(b_ok, label << ": the write record's byte enables are not the OR "
                             "of the " << n << " compose taps");
    L1C_CHECK(u.dut.mem_wr_req_addr_q == (line << kBoffW),
              label << ": mem_wr_req_addr_q was " << u.dut.mem_wr_req_addr_q
                    << ", want " << (line << kBoffW));
}

}  // namespace

// ===========================================================================
// (e) Reset
// ===========================================================================
TEST_CASE("lsu_l1: reset leaves every sibling face quiet and the unit idle",
          "[lsu_l1][rtl]") {
    Unit u;
    u.clear_cmd();
    u.dut.rst_n = 0;
    for (int k = 0; k < 4; k++) {
        u.settle();
        check_reset_quiet(u, "reset cycle " + std::to_string(k));
        L1C_CHECK(u.dut.st_idle_q == 0,
                  "st_idle_q asserted during reset, cycle " << k);
        u.commit();
    }
    u.dut.rst_n = 1;

    // st_idle_q resets low and loads `idle_now`, so it stands from the second
    // post-reset cycle onward over an untouched cache.
    u.settle();
    check_reset_quiet(u, "the first cycle out of reset");
    u.commit();
    for (int k = 0; k < 6; k++) {
        u.settle();
        check_reset_quiet(u, "idle cycle " + std::to_string(k));
        L1C_CHECK(u.dut.st_idle_q != 0,
                  "st_idle_q did not assert over an idle cache, cycle " << k);
        u.commit();
    }
}

// ===========================================================================
// (a)+(b) LOAD HIT: client slot N -> array grant N+kLoadHitGrant ->
// gb_valid_q N+kLoadHitWb
// ===========================================================================
TEST_CASE("lsu_l1: a load hit grants at N+kLoadHitGrant and writes lanes at N+kLoadHitWb",
          "[lsu_l1][rtl]") {
    Unit u;
    const Cmd c = make_cmd(0x01234u, false, 11u);
    u.tag.seed_resident(c.line);

    const int64_t kN = 3;
    int64_t grant_cycle = -1;
    int64_t gb_cycle = -1;
    int64_t done_cycle = -1;

    for (int64_t k = 0; k < kN + 16; k++) {
        const int64_t rel = k - kN;
        if (rel >= 0 && rel <= kLoadHitGrant) {
            u.drive_cmd(c);
        } else {
            u.clear_cmd();
        }
        u.settle();

        if (rel == 0) {
            L1C_CHECK(u.dut.cmd_stall == 0,
                      "the slot was refused on an otherwise empty cycle" << at(k));
            L1C_CHECK(u.lu_accepted(),
                      "the tag lookup was not presented at N" << at(k));
            L1C_CHECK(u.dut.pin_lu_q_valid != 0,
                      "the pin MISS query was not presented alongside the "
                      "lookup at N"
                          << at(k));
        }
        if (rel >= 1 && rel <= kLoadHitGrant) {
            L1C_CHECK(u.dut.cmd_stall != 0,
                      "cmd_stall dropped inside the attempt window" << at(k));
        }
        // NEGATIVE SPACE: nothing stands on the array's pins before the
        // disposition has been registered AND the rank has been loaded.
        if (rel >= 0 && rel < kLoadHitGrant) {
            L1C_CHECK(u.dut.ar_valid_q == 0,
                      "an array command stood before N+kLoadHitGrant" << at(k));
        }
        if (rel == kLoadHitGrant) {
            L1C_CHECK(u.dut.ar_valid_q != 0,
                      "no array command at N+kLoadHitGrant" << at(k));
            L1C_CHECK(u.dut.ar_op_q == kOpGather,
                      "a load hit did not present a GATHER" << at(k));
            L1C_CHECK(u.dut.ar_row_q == c.set(),
                      "the GATHER named the wrong row" << at(k));
            L1C_CHECK(u.dut.ar_compose_only_q == 0,
                      "ar_compose_only asserted on a load" << at(k));
        }
        // NEGATIVE SPACE: nothing lands in the gather buffers before the
        // replay's own result schedule.
        if (rel >= 0 && rel < kLoadHitWb) {
            L1C_CHECK(u.dut.gb_valid_q == 0,
                      "gb_valid_q asserted before N+kLoadHitWb" << at(k));
        }
        if (rel == kLoadHitWb) {
            L1C_CHECK(u.dut.gb_valid_q != 0,
                      "gb_valid_q did not assert at N+kLoadHitWb" << at(k));
        }
        L1C_CHECK(u.dut.ms_alloc_valid == 0,
                  "a hit presented an MSHR allocate" << at(k));

        if (u.granted() && grant_cycle < 0) {
            grant_cycle = k;
        }
        if (u.dut.gb_valid_q != 0 && gb_cycle < 0) {
            gb_cycle = k;
        }
        if (u.dut.cmd_done_q != 0 && done_cycle < 0) {
            done_cycle = k;
            L1C_CHECK(u.dut.cmd_retry_q == 0,
                      "a load hit reported a retry" << at(k));
            L1C_CHECK(u.dut.cmd_reason_q == kRsnOk,
                      "a load hit did not report RSN_OK" << at(k));
        }
        u.commit();
    }

    L1C_CHECK(grant_cycle == kN + kLoadHitGrant,
              "the array grant landed at cycle " << grant_cycle
                                                 << ", want N+kLoadHitGrant = "
                                                 << (kN + kLoadHitGrant));
    L1C_CHECK(gb_cycle == kN + kLoadHitWb,
              "gb_valid_q landed at cycle " << gb_cycle
                                            << ", want N+kLoadHitWb = "
                                            << (kN + kLoadHitWb));
    L1C_CHECK(done_cycle == kN + kHitDone,
              "cmd_done_q landed at cycle " << done_cycle
                                            << ", want N+kHitDone = "
                                            << (kN + kHitDone));
}

// ===========================================================================
// (a)+(b) PRIMARY LOAD MISS: the allocate is presented at N+kMissAlloc
// ===========================================================================
TEST_CASE("lsu_l1: a primary load miss presents its allocate at N+kMissAlloc",
          "[lsu_l1][rtl]") {
    Unit u;
    const Cmd c = make_cmd(0x02222u, false, 21u);

    const int64_t kN = 2;
    int64_t alloc_cycle = -1;
    int64_t rd_cycle = -1;
    int64_t done_cycle = -1;
    int64_t admit_cycle = -1;

    // The slot is held across the attempt and then RE-PRESENTED at the earliest
    // legal cycle. A miss is the asymmetric case: it retires on its ALLOCATE,
    // not on an array grant, so `busy_q` clears one cycle earlier than a
    // port-consuming command's and the face re-opens at N+kMissRepresent.
    for (int64_t k = 0; k < kN + 12; k++) {
        const int64_t rel = k - kN;
        if (rel >= 0 && rel <= kMissAlloc) {
            u.drive_cmd(c);
        } else if (rel >= kMissRepresent && rel <= kMissRepresent + kMissAlloc) {
            u.drive_cmd(c);
        } else {
            u.clear_cmd();
        }
        u.settle();

        // The face is closed for the whole attempt and opens exactly at
        // N+kMissRepresent — asserted on the eligibility wire and on the tag
        // array's accept, not inferred from a downstream effect.
        if (rel >= 1 && rel <= kMissAlloc) {
            L1C_CHECK(u.dut.cmd_stall != 0,
                      "cmd_stall dropped inside the miss's attempt window"
                          << at(k));
            L1C_CHECK(!u.lu_accepted(),
                      "a second lookup was admitted inside the attempt window"
                          << at(k));
        }
        if (rel == kMissRepresent) {
            L1C_CHECK(u.dut.cmd_stall == 0,
                      "cmd_stall did not release at N+kMissRepresent" << at(k));
            L1C_CHECK(u.lu_accepted(),
                      "the re-presented command was not admitted at "
                      "N+kMissRepresent"
                          << at(k));
            admit_cycle = k;
        }

        // NEGATIVE SPACE: nothing is committed before the registered
        // disposition — a store that allocated early could not be recalled.
        if (rel >= 0 && rel < kActLat) {
            L1C_CHECK(u.dut.ms_alloc_valid == 0,
                      "the allocate was presented before N+3" << at(k));
        }
        if (rel == kActLat) {
            L1C_CHECK(u.dut.ms_alloc_valid != 0,
                      "no allocate at N+3" << at(k));
            L1C_CHECK(u.dut.ms_alloc_line_addr == c.line,
                      "the allocate named the wrong line" << at(k));
            L1C_CHECK(u.dut.ms_alloc_is_store == 0,
                      "a load miss allocated as a store" << at(k));
            L1C_CHECK(u.dut.ms_alloc_merge == 0,
                      "an empty MSHR file reported a merge" << at(k));
        }
        // A miss consumes no lane<->line grant.
        L1C_CHECK(u.dut.ar_valid_q == 0,
                  "a load miss presented an array command" << at(k));

        if (u.dut.ms_alloc_valid != 0 && alloc_cycle < 0) {
            alloc_cycle = k;
        }
        if (u.mshr.rd_req_valid && rd_cycle < 0) {
            rd_cycle = k;
            L1C_CHECK(u.mshr.rd_req_addr == (c.line << kBoffW),
                      "the MSHR's external read named the wrong address"
                          << at(k));
        }
        if (u.dut.cmd_done_q != 0 && done_cycle < 0) {
            done_cycle = k;
            L1C_CHECK(u.dut.cmd_retry_q == 0,
                      "a clean miss reported a retry" << at(k));
        }
        u.commit();
    }

    L1C_CHECK(alloc_cycle == kN + kMissAlloc,
              "the allocate landed at cycle " << alloc_cycle
                                              << ", want N+kMissAlloc = "
                                              << (kN + kMissAlloc));
    L1C_CHECK(rd_cycle == kN + kMissReadReq,
              "the external read stood at cycle " << rd_cycle
                                                  << ", want N+kMissReadReq = "
                                                  << (kN + kMissReadReq));
    L1C_CHECK(done_cycle == kN + kMissDone,
              "cmd_done_q landed at cycle " << done_cycle
                                            << ", want N+kMissDone");
    L1C_CHECK(admit_cycle == kN + kMissRepresent,
              "the earliest legal re-presentation was admitted at "
                  << admit_cycle << ", want N+kMissRepresent = "
                  << (kN + kMissRepresent));
}

// ===========================================================================
// (a) CHAINED SECONDARY and CHAINED STORE MISS
// ===========================================================================
TEST_CASE("lsu_l1: same-line misses chain as secondaries and take no port",
          "[lsu_l1][rtl]") {
    Unit u;
    const uint32_t line = 0x03456u;
    const Cmd primary = make_cmd(line, false, 31u);
    const Cmd sec_load = make_cmd(line, false, 32u);
    const Cmd sec_store = make_cmd(line, true, 33u);

    struct Slot {
        int64_t start;
        const Cmd* cmd;
    };
    const std::array<Slot, 3> slots = {
        Slot{0, &primary}, Slot{5, &sec_load}, Slot{10, &sec_store}};

    std::array<int64_t, 3> alloc_at = {-1, -1, -1};
    std::array<bool, 3> alloc_store = {false, false, false};
    std::array<bool, 3> reported_secondary = {false, false, false};

    for (int64_t k = 0; k < 20; k++) {
        int active = -1;
        for (int s = 0; s < 3; s++) {
            const int64_t rel = k - slots[static_cast<size_t>(s)].start;
            if (rel >= 0 && rel <= kMissAlloc) {
                active = s;
            }
        }
        if (active >= 0) {
            u.drive_cmd(*slots[static_cast<size_t>(active)].cmd);
        } else {
            u.clear_cmd();
        }
        u.settle();

        // No same-line miss — load secondary or chaining store alike — may
        // touch the lane<->line port: a chaining store merges at ITS drain.
        L1C_CHECK(u.dut.ar_valid_q == 0,
                  "a chaining miss presented an array command" << at(k));

        if (u.dut.ms_alloc_valid != 0 && active >= 0) {
            const size_t s = static_cast<size_t>(active);
            if (alloc_at[s] < 0) {
                alloc_at[s] = k - slots[s].start;
                alloc_store[s] = u.dut.ms_alloc_is_store != 0;
                if (s > 0) {
                    L1C_CHECK(u.dut.ms_alloc_merge != 0,
                              "a same-line miss did not see alloc_merge"
                                  << at(k));
                }
            }
        }
        if (u.mshr.alloc_done && u.mshr.alloc_secondary) {
            for (size_t s = 1; s < 3; s++) {
                if (alloc_at[s] >= 0 && k == slots[s].start + kMissAlloc + kMshrRespLat) {
                    reported_secondary[s] = true;
                }
            }
        }
        u.commit();
    }

    L1C_CHECK(alloc_at[0] == kActLat,
              "the primary allocated at N+" << alloc_at[0] << ", want N+3");
    L1C_CHECK(alloc_at[1] == kActLat,
              "the load secondary allocated at N+" << alloc_at[1]
                                                   << ", want N+3");
    L1C_CHECK(alloc_at[2] == kActLat,
              "the chaining store miss allocated at N+" << alloc_at[2]
                                                        << ", want N+3");
    L1C_CHECK(!alloc_store[0], "the primary allocated with is_store set");
    L1C_CHECK(!alloc_store[1], "the load secondary allocated with is_store set");
    L1C_CHECK(alloc_store[2],
              "the chaining store miss allocated with is_store clear");
    L1C_CHECK(reported_secondary[1],
              "the load secondary was not reported as a secondary");
    L1C_CHECK(reported_secondary[2],
              "the chaining store miss was not reported as a secondary");

    // A CHAINING STORE'S PAYLOAD FOLLOWS ITS ALLOCATE, one column per cycle
    // over the four cycles after it (flow 6's C+4 .. C+7). The columns come off
    // the client's beat bus, which the allocate's own `cmd_dtake` started, so
    // this is the check that both halves of that handoff line up: a burst that
    // began a cycle early would carry beat 0 twice, and one that read the pin
    // without the pulse would carry it four times.
    const int64_t store_alloc = slots[2].start + kMissAlloc;
    check_pay_write_burst(u, sec_store, store_alloc,
                          "the chaining store's payload columns");
    L1C_CHECK(u.dtake_cycles.size() == 1u,
              "the run pulsed " << u.dtake_cycles.size()
                                << " payload takes, expected exactly one — the "
                                   "chaining STORE's allocate, and neither "
                                   "load's");
    L1C_CHECK(u.dtake_cycles[0] == store_alloc,
              "the payload take landed at cycle " << u.dtake_cycles[0]
                  << ", want the chaining store's allocate at " << store_alloc);

    // A LOAD ALLOCATE WRITES NO COLUMN AT ALL: its drain is a GATHER and its
    // payload is don't-care, so a face driven off the allocate alone rather
    // than off the allocate AND the direction shows up here.
    for (size_t s = 0; s < 2; s++) {
        for (int p = 0; p < kBeats; p++) {
            const size_t c = static_cast<size_t>(slots[s].start + kMissAlloc + 1 + p);
            if (c < u.pay_wr_log.size()) {
                L1C_CHECK(!u.pay_wr_log[c].valid,
                          "a LOAD's allocate presented a payload column on "
                          "cycle " << c);
            }
        }
    }
}

// ===========================================================================
// (a) WRITTEN-AROUND STORE MISS: compose-only, no MSHR, no tag, no pin
// ===========================================================================
TEST_CASE("lsu_l1: a written-around store miss composes only and allocates "
          "nothing",
          "[lsu_l1][rtl]") {
    Unit u;
    const Cmd c = make_cmd(0x04567u, true, 41u);

    const int64_t kN = 2;
    int64_t grant_cycle = -1;
    int64_t rec_cycle = -1;

    for (int64_t k = 0; k < kN + 20; k++) {
        const int64_t rel = k - kN;
        if (rel >= 0 && rel <= kLoadHitGrant) {
            u.drive_cmd(c);
        } else {
            u.clear_cmd();
        }
        u.settle();

        if (rel == kLoadHitGrant) {
            L1C_CHECK(u.dut.ar_valid_q != 0 && u.granted(),
                      "no compose-only pass at N+kLoadHitGrant" << at(k));
            L1C_CHECK(u.dut.ar_op_q == kOpScatter,
                      "a written-around store did not present a SCATTER"
                          << at(k));
            L1C_CHECK(u.dut.ar_compose_only_q != 0,
                      "ar_compose_only was clear for a non-resident store"
                          << at(k));
            grant_cycle = k;
        }
        // §5.3.1, last sentence of *Allocation*: a written-around store miss
        // reaches neither the MSHR nor the pin gate, and installs no tag.
        L1C_CHECK(u.dut.ms_alloc_valid == 0,
                  "a written-around store miss allocated an MSHR" << at(k));
        L1C_CHECK(u.dut.tg_ins_valid == 0,
                  "a written-around store miss installed a tag" << at(k));
        L1C_CHECK(u.dut.pin_set_valid_q == 0,
                  "a written-around store miss set a pin" << at(k));

        if (u.dut.mem_wr_req_valid_q != 0 && rec_cycle < 0) {
            rec_cycle = k;
            check_write_record(u, grant_cycle, c.line,
                               "the written-around store's record");
        }
        u.commit();
    }

    L1C_CHECK(grant_cycle == kN + kLoadHitGrant,
              "the compose-only grant landed at " << grant_cycle
                                                  << ", want N+kLoadHitGrant");
    L1C_CHECK(rec_cycle == grant_cycle + kStoreRecordValid,
              "the write record went valid at " << rec_cycle
                                                << ", want G+kStoreRecordValid = "
                                                << (grant_cycle + kStoreRecordValid));
    // A WRITE-AROUND IS A CLIENT SCATTER LIKE ANY OTHER on the payload face:
    // it takes its pulse at its array grant and streams the same four beats,
    // even though the array write is suppressed and the tap is its whole
    // effect.
    L1C_CHECK(u.dtake_cycles.size() >= 1u && u.dtake_cycles[0] == grant_cycle,
              "the written-around store's payload take did not land on its "
              "array grant");
    check_payload_stream(u, c, grant_cycle, "the written-around store");
}

// ===========================================================================
// (a)+(b) STORE HIT: grant G, taps G+4..G+7, record G+8, next grant G+5
// ===========================================================================
TEST_CASE("lsu_l1: a store hit's record is valid at G+8 and the next store "
          "grants at the client face's own cadence",
          "[lsu_l1][rtl]") {
    Unit u;
    const Cmd s1 = make_cmd(0x05100u, true, 51u);
    const Cmd s2 = make_cmd(0x05100u, true, 52u);
    u.tag.seed_resident(s1.line);

    const int64_t kN1 = 2;
    const int64_t kN2 = kN1 + kHitRepresent;   // the earliest re-present cycle

    int64_t g1 = -1;
    int64_t g2 = -1;
    int64_t rec_cycle = -1;

    for (int64_t k = 0; k < 30; k++) {
        const int64_t r1 = k - kN1;
        if (r1 >= 0 && r1 <= kActLat) {
            u.drive_cmd(s1);
        } else if (k >= kN2) {
            u.drive_cmd(s2);
        } else {
            u.clear_cmd();
        }
        u.settle();

        if (u.granted() && u.dut.ar_op_q == kOpScatter) {
            if (g1 < 0) {
                g1 = k;
                L1C_CHECK(u.dut.ar_compose_only_q == 0,
                          "a store HIT presented a compose-only SCATTER"
                              << at(k));
            } else if (g2 < 0) {
                g2 = k;
            }
        }
        // NEGATIVE SPACE, the store cadence: the second store's SCATTER cannot
        // stand on the port before the client face and the rank allow it. The
        // second record slot is what makes this window the face's own — a
        // controller that still serialized stores on the write path would leave
        // the port idle for the first record's whole accumulate-and-accept span
        // and grant here far later, not earlier.
        if (g1 >= 0 && g2 < 0 && k > g1 && k < g1 + kStoreCadence) {
            L1C_CHECK(u.dut.ar_valid_q == 0,
                      "a second SCATTER was presented while the write record "
                      "path was busy"
                          << at(k));
        }
        // NEGATIVE SPACE, the record's accumulation window.
        if (g1 >= 0 && k > g1 && k < g1 + kStoreRecordValid) {
            L1C_CHECK(u.dut.mem_wr_req_valid_q == 0,
                      "the write record went valid before G+8" << at(k));
        }
        if (u.dut.mem_wr_req_valid_q != 0 && rec_cycle < 0) {
            rec_cycle = k;
            check_write_record(u, g1, s1.line, "the store hit's record");
        }
        u.commit();
    }

    L1C_CHECK(g1 == kN1 + kLoadHitGrant,
              "the first store granted at " << g1 << ", want N+kLoadHitGrant");
    L1C_CHECK(rec_cycle == g1 + kStoreRecordValid,
              "the write record went valid at " << rec_cycle
                                                << ", want G+kStoreRecordValid = "
                                                << (g1 + kStoreRecordValid));
    L1C_CHECK(g2 == g1 + kStoreCadence,
              "the second store granted at " << g2
                                             << ", want G+kStoreCadence = "
                                             << (g1 + kStoreCadence));

    // THE PAYLOAD BEAT BUS, CLIENT SIDE. A store hit's pulse IS its array
    // grant, so beat p reaches the array during grant + p straight off the
    // client pin — the 2:1's client leg, on the array's own schedule, with no
    // handshake between them. Two stores with distinct payloads, so a mux that
    // latched the first one's stream would fail on the second.
    L1C_CHECK(u.dtake_cycles.size() >= 2u,
              "the run pulsed " << u.dtake_cycles.size()
                                << " payload takes, expected at least one per "
                                   "store hit (the scenario holds s2 presented, "
                                   "so a third store may follow)");
    L1C_CHECK(u.dtake_cycles[0] == g1 && u.dtake_cycles[1] == g2,
              "a store hit's payload take did not land on its array grant");
    check_payload_stream(u, s1, g1, "the first store hit");
    check_payload_stream(u, s2, g2, "the second store hit");
}

// ===========================================================================
// (a)+(b) STORE HIT AT N = 8: the record follows the TAP RUN, not a count
// ===========================================================================
TEST_CASE("lsu_l1: an eight-beat store's record launches on the run's own "
          "tap_last, four cycles later than a floor store's",
          "[lsu_l1][rtl]") {
    Unit u;
    const Cmd s = make_spread_cmd(0x05300u, true, 53u);
    u.tag.seed_resident(s.line);

    // The store's offsets put two quarters in every phase, so the array walks
    // eight beats: its taps run G+4 .. G+11 with `tap_last` on the last of
    // them, and the record — one cycle behind the run's end — goes valid at
    // G+12. THE CONSTANTS OF THE FLOOR ARE WRONG HERE BY EXACTLY FOUR CYCLES,
    // which is the point: a controller that had kept a tap counter of its own,
    // or that launched on a fixed offset from the grant, would publish the
    // record at G+8 with half the run's bytes missing.
    const int64_t kN = 2;
    const int expect_n = 2 * kBeats;
    const int64_t kRecordValid = expect_n + kTapFirst;   // one past the last tap

    int64_t grant_cycle = -1;
    int64_t rec_cycle = -1;
    int taps_seen = 0;
    int last_markers = 0;
    int64_t last_marker_cycle = -1;

    for (int64_t k = 0; k < kN + 30; k++) {
        const int64_t rel = k - kN;
        if (rel >= 0 && rel <= kActLat) {
            u.drive_cmd(s);
        } else {
            u.clear_cmd();
        }
        u.settle();

        if (u.granted() && u.dut.ar_op_q == kOpScatter && grant_cycle < 0) {
            grant_cycle = k;
            L1C_CHECK(u.dut.ar_compose_only_q == 0,
                      "a resident store presented a compose-only SCATTER"
                          << at(k));
            L1C_CHECK(u.array.beats_of(&u.dut.ar_off_q[0], u.dut.ar_mask_q,
                                       u.dut.ar_op_q) == expect_n,
                      "the spread store's command walks "
                          << u.array.beats_of(&u.dut.ar_off_q[0],
                                              u.dut.ar_mask_q, u.dut.ar_op_q)
                          << " beats, not the " << expect_n
                          << " its layout was built for" << at(k));
        }
        // The tap run as the CONTROLLER sees it: every beat of it, with the
        // end marker on exactly one cycle and that cycle the run's last.
        if (u.dut.ar_tap_valid_q != 0) {
            taps_seen++;
            L1C_CHECK(grant_cycle >= 0 && k >= grant_cycle + kTapFirst &&
                          k <= grant_cycle + expect_n + 3,
                      "a tap beat arrived outside the run's G+4 .. G+N+3 window"
                          << at(k));
        }
        if (u.dut.ar_tap_last_q != 0) {
            last_markers++;
            last_marker_cycle = k;
            L1C_CHECK(u.dut.ar_tap_valid_q != 0,
                      "ar_tap_last arrived without a tap beat" << at(k));
        }
        // NEGATIVE SPACE: the record cannot go valid until the run has ended,
        // and the floor's G+8 is inside that window here.
        if (grant_cycle >= 0 && k > grant_cycle && k < grant_cycle + kRecordValid) {
            L1C_CHECK(u.dut.mem_wr_req_valid_q == 0,
                      "the write record went valid before the tap run ended"
                          << at(k));
        }
        if (u.dut.mem_wr_req_valid_q != 0 && rec_cycle < 0) {
            rec_cycle = k;
            check_write_record(u, grant_cycle, s.line,
                               "the eight-beat store's record");
        }
        u.commit();
    }

    L1C_CHECK(grant_cycle == kN + kLoadHitGrant,
              "the spread store granted at " << grant_cycle
                                             << ", want N+kLoadHitGrant");
    L1C_CHECK(taps_seen == expect_n,
              "the controller saw " << taps_seen << " tap beats, not the run's "
                                    << expect_n);
    L1C_CHECK(last_markers == 1,
              "ar_tap_last was asserted on " << last_markers
                                             << " cycles, not exactly one");
    L1C_CHECK(last_marker_cycle == grant_cycle + expect_n + 3,
              "the run's end marker landed at " << last_marker_cycle
                                                << ", want G+N+3 = "
                                                << (grant_cycle + expect_n + 3));
    L1C_CHECK(rec_cycle == last_marker_cycle + 1,
              "the write record went valid at " << rec_cycle
                                                << ", want the cycle after the "
                                                   "run's last tap, "
                                                << (last_marker_cycle + 1));
    L1C_CHECK(rec_cycle == grant_cycle + kRecordValid,
              "the write record went valid at " << rec_cycle << ", want G+"
                                                << kRecordValid);
    L1C_CHECK(rec_cycle != grant_cycle + kStoreRecordValid,
              "the eight-beat store's record landed on the FLOOR's schedule, "
              "so the controller is not following the tap run at all");
    // THE PAYLOAD BURST IS BEATS LONG, NOT N LONG. The record has one row per
    // PHASE and the walk revisits a phase for every quarter it spreads over,
    // so an eight-beat operation still takes exactly four payload beats. A
    // burst counter that had been tied to the walk instead of to the phase
    // count would run past the record's rows here and nowhere else in the file.
    check_payload_stream(u, s, grant_cycle, "the eight-beat store");
    L1C_CHECK(u.dtake_cycles.size() >= 1u &&
                  u.dtake_cycles[0] == grant_cycle,
              "the eight-beat store's payload take did not land on its grant");
}

// ===========================================================================
// (a)+(b) THE FILL SEQUENCE and the primary's drain replay
// ===========================================================================
TEST_CASE("lsu_l1: the fill sequence hits every published cycle from B",
          "[lsu_l1][rtl]") {
    Unit u;
    const Cmd primary = make_cmd(0x06789u, false, 61u);

    // A primary load miss puts entry 0 in the file with the metadata the drain
    // replay will use.
    for (int64_t k = 0; k < 6; k++) {
        if (k <= kActLat) {
            u.drive_cmd(primary);
        } else {
            u.clear_cmd();
        }
        u.settle();
        u.commit();
    }
    L1C_CHECK(u.mshr.e[0].valid && !u.mshr.e[0].secondary,
              "the setup did not leave a primary in MSHR entry 0");

    // A response head in the L1's id range and one in the copy engine's: the
    // §5.3.4 range check decides which the cache pops.
    u.resp.q.push_back(RespStub::Ent{0u, primary.line << kBoffW});
    u.resp.q.push_back(RespStub::Ent{static_cast<uint8_t>(kCopyId), 0x1000u});

    const int64_t deliver_at = u.cycle + 2;
    bool scheduled = false;

    // B is the cycle the skid head first shows the line's beat 0.
    int64_t B = -1;
    int64_t erd_cycle = -1;
    int64_t pin_q_cycle = -1;
    int64_t fill_grant = -1;
    int64_t pin_set_cycle = -1;
    int64_t ins_cycle = -1;
    int64_t pdrain_grant = -1;
    int64_t gb_cycle = -1;
    int64_t rel_cycle = -1;
    int64_t pin_clr_cycle = -1;
    bool popped_l1_head = false;

    for (int64_t k = u.cycle; k < deliver_at + 40; k++) {
        if (!scheduled && k == deliver_at) {
            u.deliver_line(0);
            scheduled = true;
        }
        u.clear_cmd();
        u.settle();

        if (B < 0 && u.dut.sk_head_valid_q != 0 && u.dut.sk_head_beat_q == 0) {
            B = k;
        }
        const int64_t rel = (B < 0) ? -1000 : (k - B);

        if (u.dut.ms_erd_req_valid != 0 && erd_cycle < 0) {
            erd_cycle = k;
            L1C_CHECK(u.dut.ms_erd_req_idx == 0,
                      "the descriptor read named the wrong entry" << at(k));
        }
        if (u.dut.pin_fl_q_valid != 0 && pin_q_cycle < 0) {
            pin_q_cycle = k;
            L1C_CHECK(u.dut.pin_fl_q_set == primary.set(),
                      "the fill-defer query named the wrong set" << at(k));
        }
        // NEGATIVE SPACE: the install cannot be granted before the defer
        // verdict and the receipt have both landed.
        if (rel >= 0 && rel < kFillGrant) {
            L1C_CHECK(!(u.granted() && u.dut.ar_op_q == kOpFill),
                      "the install was granted before B+kFillGrant" << at(k));
        }
        if (u.granted() && u.dut.ar_op_q == kOpFill && fill_grant < 0) {
            fill_grant = k;
            L1C_CHECK(u.dut.ar_row_q == primary.set(),
                      "the install named the wrong row" << at(k));
        }
        if (u.dut.pin_set_valid_q != 0 && pin_set_cycle < 0) {
            pin_set_cycle = k;
            L1C_CHECK(u.dut.pin_set_set_q == primary.set(),
                      "the chain pin named the wrong set" << at(k));
        }
        // NEGATIVE SPACE: the tag must not flip before the install completes,
        // and the primary's replay must not be granted before it either.
        if (rel >= 0 && rel < kFillDone) {
            L1C_CHECK(u.dut.tg_ins_valid == 0,
                      "the tag was installed before B+kFillDone" << at(k));
        }
        if (rel >= 0 && rel < kPdrainGrant) {
            L1C_CHECK(!(u.granted() && u.dut.ar_op_q == kOpGather),
                      "the primary's GATHER replay was granted before "
                      "B+kPdrainGrant"
                          << at(k));
        }
        if (u.dut.tg_ins_valid != 0 && ins_cycle < 0) {
            ins_cycle = k;
            L1C_CHECK(u.dut.tg_ins_set == primary.set(),
                      "the tag install named the wrong set" << at(k));
            L1C_CHECK(u.dut.tg_ins_tag == primary.tag_field(),
                      "the tag install carried the wrong tag" << at(k));
        }
        if (u.granted() && u.dut.ar_op_q == kOpGather && pdrain_grant < 0) {
            pdrain_grant = k;
            L1C_CHECK(u.dut.ar_row_q == primary.set(),
                      "the drain replay named the wrong row" << at(k));
            check_replay_operands(u, primary, "the primary's drain replay");
        }
        // NEGATIVE SPACE: no lanes are written before the replay completes.
        if (rel >= 0 && rel < kFillLanes) {
            L1C_CHECK(u.dut.gb_valid_q == 0,
                      "gb_valid_q asserted before B+kFillLanes" << at(k));
        }
        if (u.dut.gb_valid_q != 0 && gb_cycle < 0) {
            gb_cycle = k;
        }
        if (u.dut.ms_rel_valid_q != 0 && rel_cycle < 0) {
            rel_cycle = k;
            L1C_CHECK(u.dut.ms_rel_idx_q == 0,
                      "the release named the wrong entry" << at(k));
        }
        if (u.dut.pin_clr_valid_q != 0 && pin_clr_cycle < 0) {
            pin_clr_cycle = k;
            L1C_CHECK(u.dut.pin_clr_set_q == primary.set(),
                      "the pin clear named the wrong set" << at(k));
        }
        // The entry read is re-presented every cycle of F_INSTALL, which is
        // what keeps `erd_meta_q` live for the replay without copying it here.
        if (rel >= kFillGrant + 1 && rel <= kFillDone) {
            L1C_CHECK(u.dut.ms_erd_req_valid != 0,
                      "the entry read lapsed during the install" << at(k));
            L1C_CHECK(u.dut.ms_erd_req_idx == 0,
                      "the entry read wandered off the filling entry" << at(k));
        }
        // §5.3.4's disjoint head ownership.
        if (u.dut.mem_rd_resp_valid_q != 0 &&
            u.dut.mem_rd_resp_id_q < kCopyId) {
            L1C_CHECK(u.dut.mem_rd_resp_pop != 0,
                      "the cache left its own response head un-popped" << at(k));
            popped_l1_head = true;
        }
        if (u.dut.mem_rd_resp_valid_q != 0 &&
            u.dut.mem_rd_resp_id_q >= kCopyId) {
            L1C_CHECK(u.dut.mem_rd_resp_pop == 0,
                      "the cache popped a copy-engine response head" << at(k));
        }
        u.commit();
    }

    L1C_CHECK(B >= 0, "the skid head never showed the line's beat 0");
    L1C_CHECK(erd_cycle == B,
              "the descriptor read landed at " << erd_cycle << ", want B = "
                                               << B);
    L1C_CHECK(pin_q_cycle == B + kPinQuery,
              "the fill-defer query started at " << pin_q_cycle
                                                 << ", want B+kPinQuery = " << (B + kPinQuery));
    L1C_CHECK(fill_grant == B + kFillGrant,
              "the install was granted at " << fill_grant
                                            << ", want B+kFillGrant = "
                                            << (B + kFillGrant));
    L1C_CHECK(pin_set_cycle == B + kPinSet,
              "the chain pin was set at " << pin_set_cycle
                                          << ", want B+kPinSet = "
                                          << (B + kPinSet));
    L1C_CHECK(ins_cycle == B + kFillDone,
              "the tag install was presented at " << ins_cycle
                                                  << ", want B+kFillDone = "
                                                  << (B + kFillDone));
    L1C_CHECK(pdrain_grant == B + kPdrainGrant,
              "the primary's GATHER was granted at " << pdrain_grant
                                                     << ", want B+kPdrainGrant = "
                                                     << (B + kPdrainGrant));
    L1C_CHECK(gb_cycle == B + kFillLanes,
              "the lanes were written at " << gb_cycle
                                           << ", want B+kFillLanes = "
                                           << (B + kFillLanes));
    L1C_CHECK(rel_cycle == pdrain_grant + kDrainReleaseLag,
              "the entry was released at " << rel_cycle
                                           << ", want the drain's grant + 1 = "
                                           << (B + kDrainRel));
    L1C_CHECK(pin_clr_cycle == pdrain_grant + kDrainReleaseLag,
              "an unchained primary's pin cleared at " << pin_clr_cycle
                                                       << ", want B+12 = "
                                                       << (B + kDrainRel));
    L1C_CHECK(popped_l1_head,
              "the transport response head in the L1's id range was never seen");
    L1C_CHECK(u.resp.q.size() == 1u,
              "the cache did not leave exactly the copy-engine head behind");
    L1C_CHECK(u.mshr.active == 0,
              "the MSHR file was not empty after the fill and its drain");
}

// ===========================================================================
// (b) CHAIN DRAIN: one member per BEATS cycles
// ===========================================================================
TEST_CASE("lsu_l1: a three-member chain drains at one member per BEATS cycles",
          "[lsu_l1][rtl]") {
    Unit u;
    const uint32_t line = 0x07321u;
    const Cmd primary = make_cmd(line, false, 71u);
    const Cmd sec_load = make_cmd(line, false, 72u);
    const Cmd sec_store = make_cmd(line, true, 73u);

    struct Slot {
        int64_t start;
        const Cmd* cmd;
    };
    const std::array<Slot, 3> slots = {
        Slot{0, &primary}, Slot{5, &sec_load}, Slot{10, &sec_store}};

    for (int64_t k = 0; k < 15; k++) {
        int active = -1;
        for (int s = 0; s < 3; s++) {
            const int64_t rel = k - slots[static_cast<size_t>(s)].start;
            if (rel >= 0 && rel <= kMissAlloc) {
                active = s;
            }
        }
        if (active >= 0) {
            u.drive_cmd(*slots[static_cast<size_t>(active)].cmd);
        } else {
            u.clear_cmd();
        }
        u.settle();
        u.commit();
    }
    L1C_CHECK(u.mshr.active == 0x7u,
              "the setup did not leave a three-member chain in the file");

    const int64_t deliver_at = u.cycle + 2;
    bool scheduled = false;
    int64_t B = -1;
    std::vector<int64_t> grants;
    std::vector<uint8_t> grant_ops;
    int64_t pin_clr_cycle = -1;
    int64_t store_rec_cycle = -1;

    std::vector<int64_t> sdrain_idx2_grants;

    for (int64_t k = u.cycle; k < deliver_at + 54; k++) {
        if (!scheduled && k == deliver_at) {
            u.deliver_line(0);
            scheduled = true;
        }
        u.clear_cmd();
        u.settle();

        if (B < 0 && u.dut.sk_head_valid_q != 0 && u.dut.sk_head_beat_q == 0) {
            B = k;
        }
        if (u.granted() && u.dut.ar_op_q != kOpFill) {
            grants.push_back(k);
            grant_ops.push_back(u.dut.ar_op_q);
            L1C_CHECK(u.dut.ar_row_q == (line & kSetMask),
                      "a drain named the wrong row" << at(k));
            if (grants.size() == 2u) {
                check_replay_operands(u, sec_load, "the load secondary's drain");
            }
            if (grants.size() == 3u) {
                check_replay_operands(u, sec_store,
                                      "the store secondary's drain");
            }
            if (u.dut.ar_op_q == kOpScatter) {
                sdrain_idx2_grants.push_back(k);
            }
        }
        // Only the chain's LAST member clears the pin.
        if (u.dut.pin_clr_valid_q != 0 && pin_clr_cycle < 0) {
            pin_clr_cycle = k;
        }
        if (u.dut.mem_wr_req_valid_q != 0 && store_rec_cycle < 0) {
            store_rec_cycle = k;
            check_write_record(u, grants.back(), line,
                               "the store secondary's write-through record");
        }
        u.commit();
    }

    L1C_CHECK(B >= 0, "the skid head never showed the line's beat 0");
    L1C_CHECK(grants.size() == 3u,
              "the chain produced " << grants.size() << " drains, want 3");
    if (grants.size() == 3u) {
        L1C_CHECK(grants[0] == B + kPdrainGrant,
                  "the primary's replay granted at " << grants[0]
                                                     << ", want B+kPdrainGrant = "
                                                     << (B + kPdrainGrant));
        L1C_CHECK(grants[1] == grants[0] + kChainDrainPeriod,
                  "the first secondary granted at " << grants[1]
                                                    << ", want the primary's grant "
                                                       "+ kChainDrainPeriod = "
                                                    << (grants[0] + kChainDrainPeriod));
        L1C_CHECK(grants[2] == grants[1] + kChainDrainPeriod,
                  "the second secondary granted at " << grants[2]
                                                     << ", want the previous grant "
                                                        "+ kChainDrainPeriod = "
                                                     << (grants[1] + kChainDrainPeriod));
        L1C_CHECK(grant_ops[0] == kOpGather,
                  "the primary's replay was not a GATHER");
        L1C_CHECK(grant_ops[1] == kOpGather,
                  "the load secondary's drain was not a GATHER");
        L1C_CHECK(grant_ops[2] == kOpScatter,
                  "the store secondary's drain was not a SCATTER");
        L1C_CHECK(pin_clr_cycle == grants[2] + kDrainReleaseLag,
                  "the pin cleared at " << pin_clr_cycle
                                        << ", want the LAST member's grant + kDrainReleaseLag = "
                                        << (grants[2] + kDrainReleaseLag));
        L1C_CHECK(store_rec_cycle == grants[2] + kStoreRecordValid,
                  "the store secondary's record went valid at "
                      << store_rec_cycle << ", want its G+kStoreRecordValid = "
                      << (grants[2] + kStoreRecordValid));

        // ---------------------------------------------------------------
        // THE RELEASE SCHEDULE IS UNIFORM: grant + 1, LOAD AND STORE ALIKE
        //
        // The array latched the operand record at the grant, so nothing the
        // release could disturb is still owed — and a store drain is no
        // exception even though its payload columns are read out of the
        // metadata plane for three more cycles. That read simply OUTLIVES the
        // release: the plane is column-banked per entry, the replay reads
        // column t - grant at cycle t, and a reallocating allocate at cycle A
        // writes column t - A - 1, so a same-{index, column} coincidence would
        // need an allocate into an entry still valid at its own drain's grant.
        //
        // All three are pinned as EQUALITIES against the SAME constant, and
        // the store's is pinned explicitly rather than inherited: uniformity
        // is the claim, so a store path that drifted to its own lag has to
        // fail here rather than pass by not being looked at.
        // ---------------------------------------------------------------
        auto release_of = [&](int idx) -> int64_t {
            for (const auto& r : u.rel_log) {
                if (r.second == idx) return r.first;
            }
            return -1;
        };
        L1C_CHECK(u.rel_log.size() == 3u,
                  "the chain presented " << u.rel_log.size()
                                         << " MSHR releases, want exactly 3 — "
                                            "every entry is released at its "
                                            "own drain, once");
        L1C_CHECK(release_of(0) == grants[0] + kDrainReleaseLag,
                  "the primary's entry released at " << release_of(0)
                      << ", want its LOAD drain's grant + kDrainReleaseLag = "
                      << (grants[0] + kDrainReleaseLag));
        L1C_CHECK(release_of(1) == grants[1] + kDrainReleaseLag,
                  "the load secondary released at " << release_of(1)
                      << ", want its grant + kDrainReleaseLag = "
                      << (grants[1] + kDrainReleaseLag));
        L1C_CHECK(release_of(2) == grants[2] + kDrainReleaseLag,
                  "the STORE secondary released at " << release_of(2)
                      << ", want its grant + kDrainReleaseLag = "
                      << (grants[2] + kDrainReleaseLag)
                      << " — a store drain releases on the same cycle a load "
                         "drain does; its payload read outlives the release "
                         "rather than deferring it");
        // The pin rides the release for the LAST member, which is this store —
        // pinned above at grants[2] + kDrainReleaseLag. With one lag for both
        // kinds that is the same cycle, and the two claims stay separate
        // statements because the reasons differ: the pin protects the LINE for
        // the drain's array access, the release frees the ENTRY.

        // AND THE ENTRY IS DRAINED ONCE. `l1_mshr` keeps offering an entry
        // until its release is VISIBLE, and with the array command registered
        // the rank can free and reload in consecutive cycles, so the three
        // suppression terms have to cover the rank's hold, the presented
        // release and the candidate rank's one-cycle lag with no gap between
        // them. The loop ran well past grant + 3, where the offer names the
        // promoted successor, and the file drained empty — a second drain of
        // the released entry had every chance to appear.
        L1C_CHECK(sdrain_idx2_grants.size() == 1u,
                  "MSHR entry 2 was drained " << sdrain_idx2_grants.size()
                      << " times, want exactly once — the candidate-suppression "
                         "terms must leave no gap between the rank's hold and "
                         "the promoted offer");

        // THE STORE SECONDARY'S PAYLOAD comes back out of the MSHR's columns,
        // on the array's own grant-relative schedule, and is addressed by the
        // index the RANK captured rather than by the always-published
        // candidate. THAT IS NOW THE INTERESTING HALF: the read window runs
        // grant .. grant + BEATS - 1 and the entry is released and
        // reallocatable in the middle of it, so an address that tracked the
        // live candidate — which moves the moment the release commits — would
        // stream another chain's store words into this one's replay.
        check_payload_stream(u, sec_store, grants[2],
                             "the store secondary's drain replay");
        for (int p = 0; p < kPayReadWindow; p++) {
            const int64_t c = grants[2] + p;
            L1C_CHECK(u.pay_rd_idx_log[static_cast<size_t>(c)] == 2,
                      "the payload read address on cycle " << c << " named entry "
                          << u.pay_rd_idx_log[static_cast<size_t>(c)]
                          << ", want the DRAINED entry 2 — the replay holds the "
                             "rank's captured index across the whole window, "
                             "including the cycles after its own release");
        }
        L1C_CHECK(release_of(2) < grants[2] + kPayReadWindow,
                  "the store secondary's release landed at " << release_of(2)
                      << ", at or past the end of its own payload read window ("
                      << (grants[2] + kPayReadWindow)
                      << ") — the scenario no longer exercises a read that "
                         "outlives its release");
    }
    L1C_CHECK(u.mshr.active == 0, "the chain did not drain the file empty");
}

// ===========================================================================
// (c)+(d) BOUNCE: LINE_PINNED, and the memoryless rule behind it
// ===========================================================================
TEST_CASE("lsu_l1: LINE_PINNED bounces the attempt and leaves no residue",
          "[lsu_l1][rtl]") {
    Unit u;
    // A set holding a DIFFERENT, pinned line: the §5.3.1 conjunction.
    const uint32_t victim = 0x08040u;
    const Cmd c = make_cmd(victim + (1u << kSetW), false, 81u);
    u.tag.seed_resident(victim);
    u.pin.seed_pin(victim & kSetMask);
    L1C_CHECK((c.set() == (victim & kSetMask)) && (c.line != victim),
              "the scenario did not build a same-set, different-line command");

    const int64_t kN = 2;
    int64_t done_cycle = -1;
    uint8_t reason = 0xFFu;

    for (int64_t k = 0; k < kN + 24; k++) {
        // The producer holds the slot only while cmd_stall is asserted; the
        // bounce drops it, and this producer does NOT re-present.
        if (k >= kN && k <= kN + kBounceDone - kResponseLag) {
            u.drive_cmd(c);
        } else {
            u.clear_cmd();
        }
        u.settle();

        if (u.dut.cmd_done_q != 0 && done_cycle < 0) {
            done_cycle = k;
            reason = u.dut.cmd_reason_q;
            L1C_CHECK(u.dut.cmd_retry_q != 0,
                      "LINE_PINNED did not report a retry" << at(k));
            L1C_CHECK(u.dut.cmd_stall == 0,
                      "the bounce did not release cmd_stall" << at(k));
        }
        // The bounce commits nothing, before or after.
        L1C_CHECK(u.dut.ms_alloc_valid == 0,
                  "a LINE_PINNED miss allocated an MSHR" << at(k));
        L1C_CHECK(u.dut.ar_valid_q == 0,
                  "a LINE_PINNED miss presented an array command" << at(k));
        // §5.3.3 MEMORYLESS: once the slot clears, nothing survives it.
        if (done_cycle >= 0 && k > done_cycle) {
            check_quiet(u, "after an un-re-presented bounce" + at(k));
        }
        u.commit();
    }

    L1C_CHECK(done_cycle == kN + kBounceDone,
              "the bounce reported at " << done_cycle
                                        << ", want N+kBounceDone = "
                                        << (kN + kBounceDone));
    L1C_CHECK(reason == kRsnPinned,
              "the bounce reason was " << static_cast<int>(reason)
                                       << ", want RSN_PINNED");
    L1C_CHECK(u.dut.st_idle_q != 0,
              "the cache did not return to idle after an abandoned bounce");

    // Re-presented against a cleared pin, the same command now allocates.
    u.pin.seed_unpin(victim & kSetMask);
    int64_t alloc_cycle = -1;
    const int64_t kM = u.cycle + 1;
    for (int64_t k = u.cycle; k < kM + 10; k++) {
        if (k >= kM && k <= kM + kActLat) {
            u.drive_cmd(c);
        } else {
            u.clear_cmd();
        }
        u.settle();
        if (u.dut.ms_alloc_valid != 0 && alloc_cycle < 0) {
            alloc_cycle = k;
        }
        u.commit();
    }
    L1C_CHECK(alloc_cycle == kM + kActLat,
              "the re-presented command allocated at " << alloc_cycle
                                                       << ", want M+3");
}

// ===========================================================================
// (c) BOUNCE: TAG_STALE, and the tag array's same-cycle command refusal
// ===========================================================================
TEST_CASE("lsu_l1: an install inside the attempt window bounces it TAG_STALE",
          "[lsu_l1][rtl]") {
    Unit u;
    const Cmd primary = make_cmd(0x09876u, false, 91u);
    // A different line in the SAME set as the line being filled.
    const Cmd racer = make_cmd(primary.line + (1u << kSetW), false, 92u);
    L1C_CHECK(racer.set() == primary.set(),
              "the scenario did not build a same-set racer");

    for (int64_t k = 0; k < 6; k++) {
        if (k <= kActLat) {
            u.drive_cmd(primary);
        } else {
            u.clear_cmd();
        }
        u.settle();
        u.commit();
    }

    const int64_t deliver_at = u.cycle + 2;
    bool scheduled = false;
    int64_t B = -1;
    int64_t ins_cycle = -1;
    int64_t done_cycle = -1;
    uint8_t reason = 0xFFu;

    for (int64_t k = u.cycle; k < deliver_at + 40; k++) {
        if (!scheduled && k == deliver_at) {
            u.deliver_line(0);
            scheduled = true;
        }
        // The racer is presented at B+kStaleRacerAt, so the install lands
        // INSIDE its attempt window: its latched verdict describes a tag that
        // no longer exists, and only a fresh lookup can resolve it.
        const bool in_window = (B >= 0) && (k >= B + kStaleRacerAt) &&
                               (k <= B + kStaleRacerAt + kBounceDone - kResponseLag);
        if (in_window) {
            u.drive_cmd(racer);
        } else {
            u.clear_cmd();
        }
        u.settle();

        if (B < 0 && u.dut.sk_head_valid_q != 0 && u.dut.sk_head_beat_q == 0) {
            B = k;
        }
        if (u.dut.tg_ins_valid != 0 && ins_cycle < 0) {
            ins_cycle = k;
        }
        if (u.dut.cmd_done_q != 0 && done_cycle < 0) {
            done_cycle = k;
            reason = u.dut.cmd_reason_q;
            L1C_CHECK(u.dut.cmd_retry_q != 0,
                      "the stale verdict did not report a retry" << at(k));
            L1C_CHECK(u.dut.cmd_stall == 0,
                      "the stale bounce did not release cmd_stall" << at(k));
        }
        // The bounced attempt commits nothing: it never reaches the miss path.
        L1C_CHECK(u.dut.ms_alloc_valid == 0,
                  "a stale-verdict miss allocated an MSHR" << at(k));
        u.commit();
    }

    L1C_CHECK(B >= 0, "the skid head never showed the line's beat 0");
    L1C_CHECK(ins_cycle == B + kFillDone,
              "the tag install landed at " << ins_cycle
                                           << ", want B+kFillDone = "
                                           << (B + kFillDone));
    // The racer is presented at the install cycle - 1, so its own N+kActLat
    // resolution lands two cycles past the install.
    L1C_CHECK(done_cycle == B + kStaleRacerAt + kBounceDone,
              "the stale bounce reported at " << done_cycle
                                              << ", want B+kStaleRacerAt+kBounceDone = "
                                              << (B + kStaleRacerAt + kBounceDone));
    L1C_CHECK(reason == kRsnStale,
              "the bounce reason was " << static_cast<int>(reason)
                                       << ", want RSN_STALE");
}

// ===========================================================================
// (c) The §5.3 fill/lookup refusal — st_stall_q[3], and the post-fill view
// ===========================================================================
TEST_CASE("lsu_l1: a command presented on an install cycle is refused and "
          "re-admitted the next cycle",
          "[lsu_l1][rtl]") {
    Unit u;
    const Cmd primary = make_cmd(0x0D876u, false, 131u);
    const Cmd racer = make_cmd(primary.line + (1u << kSetW), false, 132u);
    L1C_CHECK(racer.set() == primary.set(),
              "the scenario did not build a same-set racer");

    for (int64_t k = 0; k < 6; k++) {
        if (k <= kActLat) {
            u.drive_cmd(primary);
        } else {
            u.clear_cmd();
        }
        u.settle();
        u.commit();
    }

    const int64_t deliver_at = u.cycle + 2;
    bool scheduled = false;
    int64_t B = -1;
    int64_t stall3_cycle = -1;
    int64_t accept_cycle = -1;
    int64_t done_cycle = -1;
    uint8_t reason = 0xFFu;
    bool post_fill_view = false;

    for (int64_t k = u.cycle; k < deliver_at + 40; k++) {
        if (!scheduled && k == deliver_at) {
            u.deliver_line(0);
            scheduled = true;
        }
        // Presented from the install cycle onward, with nothing in flight — so
        // the refusal is the tag array's own `cmd_stall` and nothing else.
        const bool present = (B >= 0) && (k >= B + kFillDone) &&
                             (k <= B + kFillDone + kActLat + 1);
        if (present) {
            u.drive_cmd(racer);
        } else {
            u.clear_cmd();
        }
        u.settle();

        if (B < 0 && u.dut.sk_head_valid_q != 0 && u.dut.sk_head_beat_q == 0) {
            B = k;
        }
        if (B >= 0 && k == B + kFillDone) {
            L1C_CHECK(u.dut.tg_ins_valid != 0,
                      "the install did not land at B+11" << at(k));
            L1C_CHECK(u.dut.tg_cmd_stall != 0,
                      "the tag array did not refuse a same-set command on the "
                      "install cycle"
                          << at(k));
            L1C_CHECK(u.dut.cmd_stall != 0,
                      "the refusal did not reach the producer combinationally"
                          << at(k));
            L1C_CHECK(!u.lu_accepted(),
                      "the refused command was accepted anyway" << at(k));
        }
        if ((u.dut.st_stall_q & 0x8u) && stall3_cycle < 0) {
            stall3_cycle = k;
        }
        if (B >= 0 && k >= B + kFillDone && u.lu_accepted() && accept_cycle < 0) {
            accept_cycle = k;
        }
        // The re-presented command reads the COMMITTED post-fill tags: the set
        // is now valid and holds the filled line's tag, so this one misses
        // cleanly rather than seeing a half-installed line.
        if (accept_cycle >= 0 && k == accept_cycle + kVerdictLat) {
            post_fill_view = (u.dut.tg_lu_valid_q != 0) &&
                             (u.dut.tg_lu_line_valid_q != 0) &&
                             (u.dut.tg_lu_hit_q == 0);
        }
        if (accept_cycle >= 0 && u.dut.cmd_done_q != 0 && done_cycle < 0) {
            done_cycle = k;
            reason = u.dut.cmd_reason_q;
        }
        u.commit();
    }

    L1C_CHECK(B >= 0, "the skid head never showed the line's beat 0");
    L1C_CHECK(stall3_cycle == B + kFillDone + kStallReportLag,
              "st_stall_q[3] (the fill/lookup refusal) landed at "
                  << stall3_cycle << ", want the install cycle + 1 = "
                  << (B + kFillDone + kStallReportLag));
    L1C_CHECK(accept_cycle == B + kFillDone + 1,
              "the refused command was re-admitted at " << accept_cycle
                                                        << ", want the cycle "
                                                           "after the install, "
                                                        << (B + kFillDone + 1));
    L1C_CHECK(post_fill_view,
              "the re-admitted command did not resolve against the committed "
              "post-fill tags");
    // The chain pin is still up on that set when this lookup's pin query is
    // sampled, so §5.3.1's conjunction bounces it LINE_PINNED.
    L1C_CHECK(done_cycle == accept_cycle + kBounceDone,
              "the re-admitted command reported at " << done_cycle
                                                     << ", want its N+kBounceDone = "
                                                     << (accept_cycle + kBounceDone));
    L1C_CHECK(reason == kRsnPinned,
              "the re-admitted command's reason was " << static_cast<int>(reason)
                                                      << ", want RSN_PINNED "
                                                         "against the still-set "
                                                         "chain pin");
}

// ===========================================================================
// (c) WAIT IN PLACE: PORT_BUSY
// ===========================================================================
TEST_CASE("lsu_l1: PORT_BUSY holds the attempt in place without a response",
          "[lsu_l1][rtl]") {
    Unit u;
    const Cmd primary = make_cmd(0x0A100u, false, 101u);
    // A resident line in a DIFFERENT set, so the array's same-row turnaround
    // term is not what refuses the hit — the port's occupancy is.
    const Cmd hit = make_cmd(0x0A201u, false, 102u);
    L1C_CHECK(hit.set() != primary.set(),
              "the scenario needs the hit and the fill in different sets");
    u.tag.seed_resident(hit.line);

    for (int64_t k = 0; k < 6; k++) {
        if (k <= kActLat) {
            u.drive_cmd(primary);
        } else {
            u.clear_cmd();
        }
        u.settle();
        u.commit();
    }

    const int64_t deliver_at = u.cycle + 2;
    bool scheduled = false;
    int64_t B = -1;
    int64_t hit_grant = -1;
    int64_t done_cycle = -1;
    std::vector<int64_t> stall0;
    bool held_valid = false;
    uint8_t held_op = 0;
    uint32_t held_row = 0;
    uint32_t held_mask = 0;
    uint16_t held_tag = 0;
    uint8_t held_compose = 0;

    for (int64_t k = u.cycle; k < deliver_at + 26; k++) {
        if (!scheduled && k == deliver_at) {
            u.deliver_line(0);
            scheduled = true;
        }
        // Presented at B+2 so its act rank stands at B+5, one cycle into the
        // install's port occupancy.
        const bool present = (B >= 0) && (k >= B + kFillGrant + 1 - kActLat) &&
                             (k <= B + kFillGrant + kRegrant);
        if (present) {
            u.drive_cmd(hit);
        } else {
            u.clear_cmd();
        }
        u.settle();

        if (B < 0 && u.dut.sk_head_valid_q != 0 && u.dut.sk_head_beat_q == 0) {
            B = k;
        }
        if (B >= 0 && k >= B + kFillGrant + 1 + kRankLat &&
            k < B + kFillGrant + kRegrant) {
            L1C_CHECK(u.dut.ar_valid_q != 0 && u.dut.ar_op_q == kOpGather,
                      "the refused hit stopped re-presenting" << at(k));
            L1C_CHECK(!u.granted(),
                      "the hit was granted while the install held the port"
                          << at(k));
            // NO LOSS, NO MUTATION UNDER BACKPRESSURE. A refused command must
            // stand unchanged on the port until it is granted — the property
            // any registered array-command rank has to preserve, and the one a
            // stub that never stalled would leave untested.
            if (held_valid) {
                L1C_CHECK(u.dut.ar_op_q == held_op && u.dut.ar_row_q == held_row &&
                              u.dut.ar_mask_q == held_mask &&
                              u.dut.ar_tag_q == held_tag &&
                              u.dut.ar_compose_only_q == held_compose,
                          "the refused command mutated while `ar_cmd_stall` "
                          "held it"
                              << at(k));
            } else {
                held_valid = true;
                held_op = u.dut.ar_op_q;
                held_row = u.dut.ar_row_q;
                held_mask = u.dut.ar_mask_q;
                held_tag = u.dut.ar_tag_q;
                held_compose = u.dut.ar_compose_only_q;
            }
            L1C_CHECK(u.dut.cmd_stall != 0,
                      "PORT_BUSY released cmd_stall" << at(k));
            L1C_CHECK(u.dut.cmd_done_q == 0,
                      "PORT_BUSY produced a response instead of waiting"
                          << at(k));
        }
        if (u.dut.st_stall_q & 0x1u) {
            stall0.push_back(k);
        }
        if (u.granted() && u.dut.ar_op_q == kOpGather && hit_grant < 0) {
            hit_grant = k;
            L1C_CHECK(held_valid && u.dut.ar_op_q == held_op &&
                          u.dut.ar_row_q == held_row &&
                          u.dut.ar_mask_q == held_mask && u.dut.ar_tag_q == held_tag,
                      "the command finally granted is not the one that was "
                      "held under backpressure"
                          << at(k));
        }
        if (u.dut.cmd_done_q != 0 && done_cycle < 0) {
            done_cycle = k;
            L1C_CHECK(u.dut.cmd_retry_q == 0,
                      "a waited-out PORT_BUSY reported a retry" << at(k));
        }
        u.commit();
    }

    L1C_CHECK(B >= 0, "the skid head never showed the line's beat 0");
    L1C_CHECK(hit_grant == B + kFillGrant + kRegrant,
              "the hit was granted at " << hit_grant
                                        << ", want the install's regrant point "
                                           "B+kFillGrant+kRegrant = "
                                        << (B + kFillGrant + kRegrant));
    L1C_CHECK(done_cycle == B + kFillGrant + kRegrant + kResponseLag,
              "the hit reported at " << done_cycle << ", want "
                                     << (B + kFillGrant + kRegrant + kResponseLag));
    L1C_CHECK(!stall0.empty() && stall0.front() ==
                  B + kFillGrant + 1 + kRankLat + kStallReportLag,
              "st_stall_q[0] (PORT_BUSY) first stood at "
                  << (stall0.empty() ? -1 : stall0.front())
                  << ", want the first refused cycle + 1 = "
                  << (B + kFillGrant + 1 + kRankLat + kStallReportLag));
}

// ===========================================================================
// (c) WAIT IN PLACE: MSHR_FULL
// ===========================================================================
TEST_CASE("lsu_l1: MSHR_FULL holds the attempt until an entry frees",
          "[lsu_l1][rtl]") {
    Unit u;
    std::array<Cmd, kNumMshrs> fillers = {
        make_cmd(0x0B000u, false, 110u), make_cmd(0x0B101u, false, 111u),
        make_cmd(0x0B202u, false, 112u), make_cmd(0x0B303u, false, 113u)};
    const Cmd blocked = make_cmd(0x0B404u, false, 114u);

    for (int64_t k = 0; k < 20; k++) {
        int active = -1;
        for (int s = 0; s < kNumMshrs; s++) {
            const int64_t rel = k - 5 * s;
            if (rel >= 0 && rel <= kMissAlloc) {
                active = s;
            }
        }
        if (active >= 0) {
            u.drive_cmd(fillers[static_cast<size_t>(active)]);
        } else {
            u.clear_cmd();
        }
        u.settle();
        u.commit();
    }
    L1C_CHECK(u.mshr.active == 0xFu, "the setup did not fill the MSHR file");

    // The blocked miss parks; the fill of entry 0 is what eventually frees a
    // slot, and nothing else may resolve the attempt in the meantime.
    const int64_t kN = u.cycle;
    const int64_t deliver_at = kN + 5;
    bool scheduled = false;
    int64_t B = -1;
    int64_t alloc_cycle = -1;
    int64_t done_cycle = -1;
    int64_t stall1_first = -1;

    for (int64_t k = u.cycle; k < deliver_at + 44; k++) {
        if (!scheduled && k == deliver_at) {
            u.deliver_line(0);
            scheduled = true;
        }
        if (alloc_cycle < 0) {
            u.drive_cmd(blocked);
        } else if (k <= alloc_cycle) {
            u.drive_cmd(blocked);
        } else {
            u.clear_cmd();
        }
        u.settle();

        if (B < 0 && u.dut.sk_head_valid_q != 0 && u.dut.sk_head_beat_q == 0) {
            B = k;
        }
        if (u.dut.st_stall_q & 0x2u) {
            if (stall1_first < 0) {
                stall1_first = k;
            }
            L1C_CHECK(u.dut.cmd_stall != 0,
                      "MSHR_FULL released cmd_stall" << at(k));
            L1C_CHECK(u.dut.cmd_done_q == 0,
                      "MSHR_FULL produced a response instead of waiting"
                          << at(k));
        }
        if (u.dut.ms_alloc_valid != 0 &&
            u.dut.ms_alloc_line_addr == blocked.line && alloc_cycle < 0) {
            alloc_cycle = k;
            L1C_CHECK(u.dut.ms_alloc_full == 0,
                      "an allocate was presented against a full file" << at(k));
        }
        if (alloc_cycle >= 0 && u.dut.cmd_done_q != 0 && done_cycle < 0) {
            done_cycle = k;
            L1C_CHECK(u.dut.cmd_retry_q == 0,
                      "a waited-out MSHR_FULL reported a retry" << at(k));
        }
        u.commit();
    }

    L1C_CHECK(B >= 0, "the skid head never showed the line's beat 0");
    L1C_CHECK(stall1_first == kN + kActLat + kStallReportLag,
              "st_stall_q[1] (MSHR_FULL) first stood at " << stall1_first
                                                          << ", want N+kActLat+kStallReportLag = "
                                                          << (kN + kActLat + kStallReportLag));
    // The primary's drain is granted at kPdrainGrant and released one cycle
    // later, so the file has a free slot from kDrainRel+1 and the parked act
    // allocates there.
    L1C_CHECK(alloc_cycle == B + kPdrainGrant + kMshrFreeAfterDrain,
              "the parked miss allocated at " << alloc_cycle
                                              << ", want the cycle the release "
                                                 "takes effect, "
                                              << (B + kPdrainGrant + kMshrFreeAfterDrain));
    L1C_CHECK(done_cycle == alloc_cycle + kResponseLag,
              "the parked miss retired at " << done_cycle
                                            << ", want the allocate + 1");
}

// ===========================================================================
// (c) WAIT IN PLACE: WRITE_BUFFER_FULL
// ===========================================================================
// THE BACKSTOP IS THE THIRD STORE, and that is the whole content of the second
// record slot: with the transport refusing, store 1's record accumulates into
// the head slot and store 2's into the shadow, so neither is held by
// WRITE_BUFFER_FULL. Store 3 finds both slots held and waits in place — the
// §5.3 wait-rather-than-bounce shape, with the count as the gate. A controller
// with one slot would park store 2 here instead.
TEST_CASE("lsu_l1: WRITE_BUFFER_FULL holds a store once BOTH record slots are "
          "held",
          "[lsu_l1][rtl]") {
    Unit u;
    const Cmd s1 = make_cmd(0x0C120u, true, 121u);
    const Cmd s2 = make_cmd(0x0C120u, true, 122u);
    const Cmd s3 = make_cmd(0x0C120u, true, 123u);
    u.tag.seed_resident(s1.line);
    u.wr_stall = true;

    const int64_t kN1 = 2;
    const int64_t kN2 = kN1 + kHitRepresent;
    // The third store is presented on the earliest cycle its predecessor's
    // retirement allows, which is one store cadence past the second's.
    const int64_t kN3 = kN2 + kStoreCadence;
    const int64_t kRelease = 26;

    int64_t g1 = -1;
    int64_t g2 = -1;
    int64_t g3 = -1;
    int64_t rec_cycle = -1;
    int64_t stall2_first = -1;
    int64_t done3 = -1;

    for (int64_t k = 0; k < kRelease + 16; k++) {
        const int64_t r1 = k - kN1;
        if (r1 >= 0 && r1 <= kActLat) {
            u.drive_cmd(s1);
        } else if (k >= kN3) {
            u.drive_cmd(s3);
        } else if (k >= kN2) {
            u.drive_cmd(s2);
        } else {
            u.clear_cmd();
        }
        if (k == kRelease) {
            u.wr_stall = false;
        }
        u.settle();

        if (u.granted() && u.dut.ar_op_q == kOpScatter) {
            if (g1 < 0) {
                g1 = k;
            } else if (g2 < 0) {
                g2 = k;
            } else if (g3 < 0) {
                g3 = k;
            }
        }
        if (u.dut.mem_wr_req_valid_q != 0 && rec_cycle < 0) {
            rec_cycle = k;
        }
        if (u.dut.st_stall_q & 0x4u) {
            if (stall2_first < 0) {
                stall2_first = k;
            }
            L1C_CHECK(u.dut.cmd_stall != 0,
                      "WRITE_BUFFER_FULL released cmd_stall" << at(k));
        }
        // NEGATIVE SPACE. The parked THIRD store must not be granted, and must
        // produce no response, for as long as both slots are held. The second
        // store's own retirement pulse is at g2+1, so the window starts after
        // it.
        if (g2 >= 0 && k > g2 + 1 && k < kRelease + 1) {
            L1C_CHECK(g3 < 0 || g3 >= kRelease,
                      "the third store was granted while both record slots were "
                      "held"
                          << at(k));
            L1C_CHECK(u.dut.cmd_done_q == 0,
                      "the parked store produced a response" << at(k));
        }
        if (g3 >= 0 && u.dut.cmd_done_q != 0 && done3 < 0) {
            done3 = k;
        }
        u.commit();
    }

    L1C_CHECK(g1 == kN1 + kLoadHitGrant,
              "the first store granted at " << g1 << ", want N+kLoadHitGrant");
    // THE SECOND STORE IS NOT HELD. Its record goes to the shadow slot, which
    // the refusing transport does not reach.
    L1C_CHECK(g2 == g1 + kStoreCadence,
              "the second store granted at " << g2
                                             << ", want G+kStoreCadence = "
                                             << (g1 + kStoreCadence)
                                             << " — the shadow slot took its "
                                                "record with the face refusing");
    L1C_CHECK(rec_cycle == g1 + kStoreRecordValid,
              "the record went valid at " << rec_cycle
                                          << ", want G+kStoreRecordValid");
    L1C_CHECK(stall2_first == kN3 + kActLat + kStallReportLag,
              "st_stall_q[2] (WRITE_BUFFER_FULL) first stood at "
                  << stall2_first << ", want the parked act's first cycle + 1 = "
                  << (kN3 + kActLat + kStallReportLag));
    L1C_CHECK(g3 == kRelease + kWthruFreeLag + kRankLat,
              "the third store granted at " << g3
                                            << ", want the cycle after the "
                                               "transport took the head record, "
                                            << (kRelease + kWthruFreeLag + kRankLat));
    L1C_CHECK(done3 == g3 + kResponseLag,
              "the third store retired at " << done3 << ", want its grant + 1");
}

// ===========================================================================
// THE ARRAY COMMAND RANK: priority applies at the LOAD, and the load HOLDS
// ===========================================================================
TEST_CASE("lsu_l1: the array rank arbitrates at its load and holds what it "
          "loaded",
          "[lsu_l1][rtl]") {
    Unit u;
    const uint32_t line = 0x0E321u;
    const Cmd primary = make_cmd(line, false, 141u);
    const Cmd sec_a = make_cmd(line, false, 142u);
    const Cmd sec_b = make_cmd(line, false, 143u);
    // The contending client command: resident, and in a DIFFERENT set, so the
    // array's same-row turnaround is not what decides this.
    const Cmd hit = make_cmd(0x0E4A2u, false, 144u);
    L1C_CHECK(hit.set() != primary.set(),
              "the scenario needs the hit and the chain in different sets");
    u.tag.seed_resident(hit.line);

    struct Slot {
        int64_t start;
        const Cmd* cmd;
    };
    const std::array<Slot, 3> slots = {
        Slot{0, &primary}, Slot{6, &sec_a}, Slot{12, &sec_b}};
    for (int64_t k = 0; k < 18; k++) {
        int active = -1;
        for (int s = 0; s < 3; s++) {
            const int64_t rel = k - slots[static_cast<size_t>(s)].start;
            if (rel >= 0 && rel <= kMissAlloc) {
                active = s;
            }
        }
        if (active >= 0) {
            u.drive_cmd(*slots[static_cast<size_t>(active)].cmd);
        } else {
            u.clear_cmd();
        }
        u.settle();
        u.commit();
    }
    L1C_CHECK(u.mshr.active == 0x7u,
              "the setup did not leave a three-member chain in the file");

    const int64_t deliver_at = u.cycle + 2;
    bool scheduled = false;
    int64_t B = -1;
    int64_t contend = -1;    // the cycle the client act and a candidate collide
    int64_t hit_load = -1;   // the cycle the rank takes the hit
    int64_t hit_grant = -1;
    int64_t done_cycle = -1;
    int drains = 0;
    bool drain_won = false;

    for (int64_t k = u.cycle; k < deliver_at + 50; k++) {
        if (!scheduled && k == deliver_at) {
            u.deliver_line(0);
            scheduled = true;
        }
        // Presented so the act stands on the very cycle the first secondary's
        // candidate is offered — the two contend for the rank's single load.
        const bool present = (contend >= 0) && (k >= contend - kActLat) &&
                             (hit_grant < 0);
        if (present) {
            u.drive_cmd(hit);
        } else {
            u.clear_cmd();
        }
        u.settle();

        if (B < 0 && u.dut.sk_head_valid_q != 0 && u.dut.sk_head_beat_q == 0) {
            B = k;
            contend = B + kPdrainGrant + kSdrainOffer;
        }

        // PRIORITY AT THE LOAD. On the contention cycle the drain must take the
        // rank; the hit must not. One cycle later the rank carries the DRAIN.
        if (contend >= 0 && k == contend + 1) {
            L1C_CHECK(u.dut.ar_valid_q != 0,
                      "the rank was empty the cycle after the contention"
                          << at(k));
            L1C_CHECK(u.dut.ar_row_q == primary.set(),
                      "the rank took the client HIT over a chain drain — "
                      "FILL > drain > HIT is applied at the rank's LOAD"
                          << at(k));
            drain_won = true;
        }

        if (u.granted()) {
            // The install shares the chain's row, so a drain is a non-FILL
            // grant on it.
            if (u.dut.ar_row_q == primary.set() && u.dut.ar_op_q != kOpFill) {
                drains++;
            } else if (u.dut.ar_row_q == hit.set() && hit_grant < 0) {
                hit_grant = k;
                L1C_CHECK(u.dut.ar_tag_q == hit.tag,
                          "the granted hit is not the command that was held"
                              << at(k));
            }
        }
        // THE LOAD HOLDS. From the cycle the rank takes the hit until its
        // grant, nothing may displace it — not a later chain candidate, not
        // anything. A rank that could be reloaded under backpressure would
        // silently DROP this command.
        if (hit_load < 0 && hit_grant < 0 && u.dut.ar_valid_q != 0 &&
            u.dut.ar_row_q == hit.set() && drain_won) {
            hit_load = k;
        }
        if (hit_load >= 0 && hit_grant < 0 && k > hit_load) {
            L1C_CHECK(u.dut.ar_valid_q != 0,
                      "the held command vanished from the rank" << at(k));
            L1C_CHECK(u.dut.ar_row_q == hit.set() &&
                          u.dut.ar_tag_q == hit.tag,
                      "a competing requester displaced the command the rank "
                      "was holding under `ar_cmd_stall`"
                          << at(k));
        }
        if (hit_grant >= 0 && u.dut.cmd_done_q != 0 && done_cycle < 0) {
            done_cycle = k;
            L1C_CHECK(u.dut.cmd_retry_q == 0,
                      "the held hit reported a retry" << at(k));
        }
        u.commit();
    }

    L1C_CHECK(B >= 0, "the skid head never showed the line's beat 0");
    L1C_CHECK(drain_won,
              "the contention cycle never arrived, so nothing was arbitrated");
    L1C_CHECK(hit_load >= 0, "the rank never took the contending hit");
    L1C_CHECK(hit_grant > hit_load,
              "the held hit was granted at " << hit_grant
                                             << ", which is not after its rank "
                                                "load at "
                                             << hit_load);
    L1C_CHECK(done_cycle == hit_grant + kResponseLag,
              "the held hit retired at " << done_cycle
                                         << ", want its grant + kResponseLag");
    L1C_CHECK(drains == 3,
              "the chain produced " << drains << " drains alongside the "
                                                 "contending hit, want 3");
    L1C_CHECK(u.mshr.active == 0,
              "the chain did not drain the file empty");
}
