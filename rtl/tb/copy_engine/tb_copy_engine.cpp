// tb_copy_engine — SMOKE coverage for rtl/core/copy_engine.sv, the
// asynchronous global->SMEM copy engine (spec §2.7, §4.6.2, §5.3.4, §5.7).
// The unit is standalone — nothing instantiates it yet — and its exploration
// window is open, so per rtl/CLAUDE.md § Test-authoring timing this is the
// mechanical smoke gate rather than a directed L1 suite: one scenario per
// contract the module header states outright, checked against a reference
// written from the SPEC. SVA, mutation arms and L2/L3 are authored once the
// microarchitecture settles.
//
// THE REFERENCE IS THE DESCRIPTOR, EXPANDED BY HAND. Three independent
// restatements of spec text, none of them read off the DUT and none of them
// calling into the simulator:
//
//   1. COVERING LINE READS (spec §4.6.2). Row r reads the aligned lines
//      covering [G + r*S, G + r*S + L): line0 = (G + r*S) / 128 and
//      ceil(((G + r*S) mod 128 + L) / 128) of them, rows in order, lines
//      within a row in order, with NO reuse across rows — a descriptor whose
//      consecutive rows share a source line re-fetches it, which is a spec-
//      pinned property and therefore part of the expectation.
//   2. WRITE GROUPS (spec §2.7.2 + §5.7). Row r is written as ceil(L/64)
//      conflict-free bank-row groups; group g carries the row's source words
//      [16g, 16g+16). Word j of row r goes to destination byte
//      D + r*L + 4j (LINEAR) or the §2.7.2 TILE closed form restated below,
//      and is DROPPED when that lands outside the scratchpad. The presented
//      record for a kept word sits at SOURCE SLOT = its destination bank, and
//      carries row = (d >> 6) & 0x1FF and the source word — the client write
//      form, with the butterfly at identity.
//   3. COMPLETION (spec §4.6.2). One pulse per descriptor, at most one per
//      cycle, strictly in FIFO ARRIVAL ORDER, carrying the issuing warp.
//
// WHAT IS AND IS NOT PINNED TO A CYCLE. The unit is mid-window and its
// internal cadence is expected to move (its header's divergences D2/D3
// especially), so the scenarios pin ORDER, CONTENT and the handshake
// invariants rather than absolute cycles — with one exception the contract
// makes cycle-exact by nature: the writeback-stall FREEZE, where the claim IS
// "this cycle produces nothing".
#include "catch.hpp"

#include "Vcopy_engine.h"
#include "verilated.h"

#include "smem_tb_common.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <deque>
#include <map>
#include <string>
#include <vector>

namespace {

// Geometry, restated from the shipped defaults rather than read from the DUT:
// lsu_pkg (NUM_MSHRS 4, COPY_MAX_INFLIGHT 8, LINE_BYTES 128, LINE_BEATS 4,
// AVL_DATA_W 256) and smem_pkg (BANKS 16, WREC_W 42, OOB_BYTES 32768).
constexpr uint32_t kNumMshrs = 4;
constexpr uint32_t kSlots = 8;
constexpr uint32_t kLineBytes = 128;
constexpr uint32_t kLineWords = kLineBytes / 4;
constexpr uint32_t kBeats = 4;
constexpr uint32_t kBeatWords = 8;
constexpr uint32_t kBanks = 16;
// The write-network record, in the packing smem_pkg declares — restated with
// the same names tb/butterfly_net/ and tb/smem_unit/ use.
constexpr int kRecW = 42;                  // {valid, row[8:0], data[31:0]}
constexpr int kRecRowLsb = 32;
constexpr int kRecRowW = 9;                // smem_pkg::BANK_ROW_W
constexpr int kRecValidBit = 41;
constexpr uint32_t kRecRowMask = (1u << kRecRowW) - 1u;
constexpr uint32_t kOobBytes = 32768;
constexpr uint32_t kFifoDepth = 16;

using GroupRec = std::array<uint64_t, kBanks>;

// The tree's `INFO` + `REQUIRE` check shape (`tb/lsu_cluster/`'s): the message
// is attached to the assertion rather than raised by a `FAIL` the following
// `REQUIRE` could never reach, and every check still counts one assertion.
#define CE_CHECK(cond, msg)                          \
    do {                                             \
        const bool ce_ok_ = static_cast<bool>(cond); \
        INFO(msg);                                   \
        REQUIRE(ce_ok_);                             \
    } while (0)

std::string dec(int64_t v) { return std::to_string(v); }

std::string hex32(uint64_t v) {
    static const char* kDigits = "0123456789abcdef";
    std::string s = "0x";
    for (int i = 7; i >= 0; i--) {
        s += kDigits[(v >> (i * 4)) & 0xFu];
    }
    return s;
}

// The external memory the transport serves: a pure function of the word
// address, so a beat that arrived under the wrong id or landed in the wrong
// lane cannot be mistaken for the right one.
uint32_t src_word(uint32_t word_addr) {
    return (word_addr * 0x9E3779B9u) ^ 0x5A5A1234u ^ (word_addr << 3);
}

// ---------------------------------------------------------------------------
// The descriptor, and the spec's expansion of it
// ---------------------------------------------------------------------------
struct Desc {
    uint32_t warp = 0;
    uint32_t g = 0;     // global source base
    uint32_t d = 0;     // scratchpad destination base
    uint32_t s = 0;     // global row stride
    uint32_t l = 0;     // row bytes
    uint32_t r = 0;     // rows
    uint32_t mode = 0;  // 0 LINEAR, 1 TILE
};

// Spec §2.7.2's TILE closed form, restated: the plain row-major GROUPED
// address followed by the §2.2 self-keyed intra-tile XOR row swizzle.
uint32_t tile_dest(uint32_t base, uint32_t row_bytes, uint32_t row,
                   uint32_t col) {
    const uint32_t d = base + (row >> 4) * (row_bytes / 16u) * 256u +
                       (col >> 4) * 256u + ((row & 15u) << 4) + (col & 15u);
    return d ^ ((d >> 4) & 0x70u);
}

uint32_t dest_byte(const Desc& dd, uint32_t row, uint32_t col) {
    if (dd.mode == 0) {
        return dd.d + row * dd.l + col;
    }
    return tile_dest(dd.d, dd.l, row, col);
}

// Spec §4.6.2's covering aligned line reads, rows in order, no reuse.
std::vector<uint32_t> expected_lines(const Desc& dd) {
    std::vector<uint32_t> lines;
    for (uint32_t row = 0; row < dd.r; row++) {
        const uint32_t row_src = dd.g + row * dd.s;
        const uint32_t off = row_src % kLineBytes;
        const uint32_t n = (off + dd.l + kLineBytes - 1u) / kLineBytes;
        for (uint32_t i = 0; i < n; i++) {
            lines.push_back((row_src / kLineBytes) + i);
        }
    }
    return lines;
}

// Spec §5.7 + §2.7.2: the presented client records, group by group, row by
// row. A record is {valid, row[8:0], data[31:0]} at the source slot equal to
// its destination bank; a word whose destination leaves the scratchpad is
// dropped (valid cleared, row and data zero).
std::vector<GroupRec> expected_groups(const Desc& dd) {
    std::vector<GroupRec> out;
    const uint32_t words = dd.l / 4u;
    const uint32_t ngroups = (words + kBanks - 1u) / kBanks;
    for (uint32_t row = 0; row < dd.r; row++) {
        const uint32_t row_src_word = (dd.g + row * dd.s) / 4u;
        for (uint32_t g = 0; g < ngroups; g++) {
            GroupRec rec{};
            rec.fill(0);
            for (uint32_t k = 0; k < kBanks; k++) {
                const uint32_t j = g * kBanks + k;
                if (j >= words) continue;
                const uint32_t db = dest_byte(dd, row, j * 4u);
                if (db >= kOobBytes) continue;
                const uint32_t pos = (db >> 2) & (kBanks - 1u);
                const uint64_t bank_row = (db >> 6) & kRecRowMask;
                const uint64_t data = src_word(row_src_word + j);
                // A group's destination banks are DISTINCT by descriptor
                // legality (spec §2.7.2), which is the whole reason the DUT may
                // OR its records onto one position bus. If the reference ever
                // overwrote here, both sides would agree by coincidence and the
                // group check would be vacuous.
                CE_CHECK(rec[pos] == 0,
                         "reference: row " + dec(row) + " group " + dec(g) +
                             " puts two words on bank " + dec(pos));
                rec[pos] = (1ull << kRecValidBit) |
                           (bank_row << kRecRowLsb) | data;
            }
            out.push_back(rec);
        }
    }
    return out;
}

std::string show_rec(uint64_t r) {
    if ((r >> kRecValidBit) == 0) return "invalid(" + hex32(r) + ")";
    return "{row=" + dec(static_cast<int64_t>((r >> kRecRowLsb) & kRecRowMask)) +
           ", data=" + hex32(r & 0xFFFFFFFFu) + "}";
}

// ---------------------------------------------------------------------------
// The harness. present() settles the cycle with the clock low — outputs read
// there are the registered state for the whole cycle, and inputs driven there
// are what the closing edge sees. step() samples, checks the per-cycle
// invariants and takes the edge.
//
// The transport model is `lsu_mem_if`'s SM face restated: read acceptance is
// unconditional, a line returns as LINE_BEATS id- and index-tagged beats in
// ascending order under one id, returns are in ISSUE ORDER, and the response
// metadata becomes visible one cycle after a read's LAST beat (the
// show-ahead head the two clients share).
// ---------------------------------------------------------------------------
class Eng {
public:
    Vcopy_engine dut;
    int64_t cycle = 0;

    // Transport knobs.
    int64_t latency = 6;    // accept -> first beat
    int64_t beat_gap = 1;   // cycles between beats of one read
    int64_t read_gap = 2;   // idle cycles between reads
    bool respond = true;    // false: reads are accepted and never returned

    // Observations.
    std::vector<std::pair<uint32_t, uint32_t>> issues;  // (line addr, id)
    std::vector<int64_t> issue_cycles;
    std::vector<GroupRec> presents;
    std::vector<int64_t> present_cycles;
    std::vector<std::pair<int64_t, uint32_t>> comps;  // (cycle, warp)
    int64_t acquires = 0;
    int64_t resp_pops = 0;

    Eng() {
        dut.stall = 0;
        dut.acc_valid_q = 0;
        poison_acc();
        dut.mem_rd_slot_staged = 0;
        dut.mem_resp_valid_q = 0;
        dut.mem_resp_id_q = 0;
        dut.fill_beat_valid_q = 0;
        dut.fill_beat_id_q = 0;
        dut.fill_beat_idx_q = 0;
        for (uint32_t i = 0; i < kBeatWords; i++) dut.fill_beat_data_q[i] = 0;
        dut.eng_wr_port_busy_q = 0;
        dut.strm_owned_q = 0;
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

    // Descriptor fields driven to values no scenario uses, so a unit that read
    // one outside the accept cycle builds a record that cannot match.
    void poison_acc() {
        dut.acc_warp_q = 0x7;
        dut.acc_g_q = 0xDEAD0000u;
        dut.acc_d_q = 0xBEEF0000u;
        dut.acc_s_q = 0xF00D0000u;
        dut.acc_l_q = 0xFFFCu;
        dut.acc_r_q = 0xFFFu;
        dut.acc_mode_q = 0xF;
    }

    void offer(const Desc& dd) {
        dut.acc_valid_q = 1;
        dut.acc_warp_q = static_cast<uint8_t>(dd.warp);
        dut.acc_g_q = dd.g;
        dut.acc_d_q = dd.d;
        dut.acc_s_q = dd.s;
        dut.acc_l_q = static_cast<uint16_t>(dd.l);
        dut.acc_r_q = static_cast<uint16_t>(dd.r);
        dut.acc_mode_q = static_cast<uint8_t>(dd.mode);
    }

    // --- transport model ----------------------------------------------------
    struct Beat {
        uint32_t id;
        uint32_t idx;
        uint32_t line;
    };
    std::map<int64_t, Beat> beat_sched;
    std::map<int64_t, std::vector<uint32_t>> meta_sched;
    std::deque<uint32_t> meta_q;
    int64_t next_beat_cycle = 0;

    void accept_read(uint32_t id, uint32_t line) {
        if (!respond) return;
        int64_t start = std::max(next_beat_cycle, cycle + latency);
        for (uint32_t k = 0; k < kBeats; k++) {
            beat_sched[start + static_cast<int64_t>(k) * beat_gap] =
                Beat{id, k, line};
        }
        const int64_t last = start + static_cast<int64_t>(kBeats - 1) * beat_gap;
        meta_sched[last + 1].push_back(id);
        next_beat_cycle = last + beat_gap + read_gap;
    }

    void drive_transport() {
        auto bit = beat_sched.find(cycle);
        if (bit != beat_sched.end()) {
            dut.fill_beat_valid_q = 1;
            dut.fill_beat_id_q = static_cast<uint8_t>(bit->second.id);
            dut.fill_beat_idx_q = static_cast<uint8_t>(bit->second.idx);
            const uint32_t base =
                bit->second.line * kLineWords + bit->second.idx * kBeatWords;
            for (uint32_t w = 0; w < kBeatWords; w++) {
                dut.fill_beat_data_q[w] = src_word(base + w);
            }
        } else {
            dut.fill_beat_valid_q = 0;
            dut.fill_beat_id_q = 0xF;
            dut.fill_beat_idx_q = 0;
            for (uint32_t w = 0; w < kBeatWords; w++) {
                dut.fill_beat_data_q[w] = 0xBAD00000u + w;
            }
        }
        auto mit = meta_sched.find(cycle);
        if (mit != meta_sched.end()) {
            for (uint32_t id : mit->second) meta_q.push_back(id);
            meta_sched.erase(mit);
        }
        dut.mem_resp_valid_q = meta_q.empty() ? 0 : 1;
        dut.mem_resp_id_q =
            static_cast<uint8_t>(meta_q.empty() ? 0xF : meta_q.front());
    }

    // Read-slot gating for the scenario that needs the walker's row start to
    // land on an exact cycle. While armed, the cache claims the slot on every
    // cycle except the first `slot_free_budget` of them and the one named by
    // `slot_free_at`. The budget is counted in CYCLES OFFERED, not in requests
    // observed: `mem_rd_req_valid_q` is registered and the TB's own loop adds a
    // second cycle, so a gate armed off the observed issue count would arm two
    // decisions late. Off by default -- the other scenarios drive
    // `mem_rd_slot_staged` themselves.
    bool slot_gate = false;
    int64_t slot_free_budget = 0;
    int64_t slot_free_at = -1;

    // The latest response-metadata cycle still scheduled — i.e. the cycle the
    // LAST read accepted so far becomes visible at the head.
    int64_t last_meta_cycle() const {
        int64_t last = -1;
        for (const auto& kv : meta_sched) last = std::max(last, kv.first);
        return last;
    }

    void present() {
        drive_transport();
        if (slot_gate) {
            const bool free_now = (slot_free_budget > 0) || (cycle == slot_free_at);
            if (slot_free_budget > 0) slot_free_budget--;
            dut.mem_rd_slot_staged = free_now ? 0 : 1;
        }
        dut.clk = 0;
        dut.eval();
    }

    // Per-cycle invariants the header states outright, checked on every cycle
    // of every scenario rather than in one scenario of their own.
    void check_invariants() {
        if (dut.eng_cl_en) {
            CE_CHECK(dut.eng_owned_q != 0,
                     "cycle " + dec(cycle) +
                         ": a group was presented without the committed grant");
            CE_CHECK(dut.eng_cl_mode == 0 && dut.eng_cl_value == 0,
                     "cycle " + dec(cycle) +
                         ": the write network must be driven at identity");
        }
        if (dut.eng_acquire) {
            CE_CHECK(dut.eng_wr_port_busy_q == 0,
                     "cycle " + dec(cycle) +
                         ": the grant was acquired over a draining SHST");
            CE_CHECK(dut.eng_owned_q == 0,
                     "cycle " + dec(cycle) +
                         ": acquire asserted while the grant was already held");
        }
        if (dut.mem_resp_pop) {
            CE_CHECK(dut.mem_resp_valid_q != 0,
                     "cycle " + dec(cycle) + ": popped an absent response head");
            CE_CHECK(dut.mem_resp_id_q >= kNumMshrs,
                     "cycle " + dec(cycle) +
                         ": popped a head outside the engine's id range");
        }
        if (dut.mem_rd_req_valid_q) {
            CE_CHECK((dut.mem_rd_req_addr_q % kLineBytes) == 0,
                     "cycle " + dec(cycle) +
                         ": a read request was not line aligned");
            CE_CHECK(dut.mem_rd_req_id_q >= kNumMshrs &&
                         dut.mem_rd_req_id_q < kNumMshrs + kSlots,
                     "cycle " + dec(cycle) +
                         ": a read request left the engine's id range");
        }
    }

    void sample() {
        check_invariants();
        if (dut.mem_rd_req_valid_q) {
            issues.emplace_back(dut.mem_rd_req_addr_q / kLineBytes,
                                dut.mem_rd_req_id_q);
            issue_cycles.push_back(cycle);
            accept_read(dut.mem_rd_req_id_q, dut.mem_rd_req_addr_q / kLineBytes);
        }
        if (dut.eng_acquire) acquires++;
        if (dut.mem_resp_pop) {
            resp_pops++;
            meta_q.pop_front();
        }
        if (dut.eng_cl_en) {
            GroupRec rec{};
            for (uint32_t p = 0; p < kBanks; p++) {
                const int base = static_cast<int>(p) * kRecW;
                const uint32_t data =
                    smem_tb::get_field(dut.eng_cl_rec.data(), base, 32);
                const uint32_t row = smem_tb::get_field(
                    dut.eng_cl_rec.data(), base + kRecRowLsb, kRecRowW);
                const uint32_t valid = smem_tb::get_field(
                    dut.eng_cl_rec.data(), base + kRecValidBit, 1);
                rec[p] = valid ? ((1ull << kRecValidBit) |
                                  (static_cast<uint64_t>(row) << kRecRowLsb) |
                                  data)
                               : 0;
                if (!valid) {
                    CE_CHECK(row == 0 && data == 0,
                             "cycle " + dec(cycle) + ": invalid record at slot " +
                                 dec(p) + " must be driven all-zero");
                }
            }
            presents.push_back(rec);
            present_cycles.push_back(cycle);
        }
        if (dut.comp_valid_q) {
            comps.emplace_back(cycle, dut.comp_warp_q);
        }
    }

    void advance() {
        dut.clk = 1;
        dut.eval();
        cycle++;
        dut.acc_valid_q = 0;
        poison_acc();
    }

    void step(int n = 1) {
        for (int i = 0; i < n; i++) {
            present();
            sample();
            advance();
        }
    }

    // Runs until `done` holds or the budget is spent.
    template <typename F>
    void run_until(F done, int budget, const std::string& what) {
        for (int i = 0; i < budget; i++) {
            if (done()) return;
            step();
        }
        CE_CHECK(done(), "timed out waiting for " + what + " after " +
                             dec(budget) + " cycles");
    }
};

// Offers one descriptor on the next cycle (the accept face is a one-cycle
// registered presentation; the scheduler's occupancy gate is what keeps it off
// a full queue).
void push_desc(Eng& e, const Desc& dd) {
    CE_CHECK(e.dut.fifo_full_q == 0,
             "cycle " + dec(e.cycle) + ": pushed into a full command FIFO");
    e.offer(dd);
    e.step();
}

void check_lines(Eng& e, const std::vector<uint32_t>& want) {
    CE_CHECK(e.issues.size() == want.size(),
             "line-read count: got " + dec(static_cast<int64_t>(e.issues.size())) +
                 ", want " + dec(static_cast<int64_t>(want.size())));
    for (size_t i = 0; i < want.size(); i++) {
        CE_CHECK(e.issues[i].first == want[i],
                 "line read " + dec(static_cast<int64_t>(i)) + ": got line " +
                     hex32(e.issues[i].first) + ", want " + hex32(want[i]));
        // The ring allocator: the k-th line of a descriptor takes slot k mod
        // COPY_MAX_INFLIGHT, so the id is NUM_MSHRS + that.
        CE_CHECK(e.issues[i].second == kNumMshrs + (i % kSlots),
                 "line read " + dec(static_cast<int64_t>(i)) + ": got id " +
                     dec(e.issues[i].second) + ", want " +
                     dec(kNumMshrs + (i % kSlots)));
    }
    for (size_t i = 1; i < e.issue_cycles.size(); i++) {
        CE_CHECK(e.issue_cycles[i] > e.issue_cycles[i - 1],
                 "two line reads were issued on one cycle");
    }
}

void check_groups(Eng& e, const std::vector<GroupRec>& want) {
    CE_CHECK(e.presents.size() == want.size(),
             "presented group count: got " +
                 dec(static_cast<int64_t>(e.presents.size())) + ", want " +
                 dec(static_cast<int64_t>(want.size())));
    for (size_t i = 0; i < want.size(); i++) {
        for (uint32_t p = 0; p < kBanks; p++) {
            CE_CHECK(e.presents[i][p] == want[i][p],
                     "group " + dec(static_cast<int64_t>(i)) + " slot " +
                         dec(p) + ": got " + show_rec(e.presents[i][p]) +
                         ", want " + show_rec(want[i][p]));
        }
    }
    for (size_t i = 1; i < e.present_cycles.size(); i++) {
        CE_CHECK(e.present_cycles[i] > e.present_cycles[i - 1],
                 "two groups were presented on one cycle");
    }
}

// The descriptors the scenarios share. Each is legal by spec §2.7.2 and each
// exercises a different corner of the address generator.

// LINEAR, unaligned source: the row starts three words into its line and each
// row spans two covering lines, so every group straddles two buffer entries.
const Desc kLinearStraddle{/*warp*/ 2,     /*g*/ 0x100Cu, /*d*/ 0x400u,
                           /*s*/ 200u,     /*l*/ 128u,    /*r*/ 3u,
                           /*mode*/ 0u};

// TILE: L = 64 puts one group per row and spreads that group's four 16-byte
// chunks across four destination tile slots (four distinct bank rows). The
// source offset makes row 0 start in the low half of its line and row 1 in the
// high half, so both entry-start parities are covered.
const Desc kTile{/*warp*/ 5,   /*g*/ 0x810u, /*d*/ 0x2000u,
                 /*s*/ 64u,    /*l*/ 64u,    /*r*/ 4u,
                 /*mode*/ 1u};

// LINEAR, three covering lines per row: the row's entry walk crosses two slot
// boundaries, so the formatter's ascending {slot, half} pointer and its
// half-line clamp are both exercised past the two-entry case.
const Desc kLinearMultiLine{/*warp*/ 4,   /*g*/ 0x2004u, /*d*/ 0x100u,
                            /*s*/ 512u,   /*l*/ 320u,    /*r*/ 2u,
                            /*mode*/ 0u};

// LINEAR, aligned and single-line: the simplest shape, one group per row.
const Desc kLinearSmall{/*warp*/ 1,   /*g*/ 0x2000u, /*d*/ 0x800u,
                        /*s*/ 128u,   /*l*/ 64u,     /*r*/ 2u,
                        /*mode*/ 0u};

// LINEAR straddling the top of the scratchpad: the row's first 24 words land,
// the last 8 do not, so the second group is presented with a PARTIAL valid set
// and the dropped records must be all-zero (spec §5.7's clamp-tolerant drop —
// an undropped record would truncate into a live row).
const Desc kLinearOob{/*warp*/ 3,   /*g*/ 0x3000u, /*d*/ 32768u - 96u,
                      /*s*/ 128u,   /*l*/ 128u,    /*r*/ 1u,
                      /*mode*/ 0u};

}  // namespace

TEST_CASE("CopyEngine: a LINEAR descriptor reads its covering lines and writes "
          "its rows", "[rtl][copy_engine]") {
    Eng e;
    const Desc dd = kLinearStraddle;
    const auto want_lines = expected_lines(dd);
    const auto want_groups = expected_groups(dd);

    push_desc(e, dd);
    e.run_until([&] { return e.comps.size() == 1; }, 600, "the descriptor");

    check_lines(e, want_lines);
    check_groups(e, want_groups);
    CE_CHECK(e.comps[0].second == dd.warp,
             "completion carried warp " + dec(e.comps[0].second) + ", want " +
                 dec(dd.warp));
    CE_CHECK(e.resp_pops == static_cast<int64_t>(want_lines.size()),
             "response pops: got " + dec(e.resp_pops) + ", want one per line");

    // Drain: busy_q falls once the queue, the row window and the line buffers
    // are all empty (spec §4.6.2's drain predicate).
    e.run_until([&] { return e.dut.busy_q == 0; }, 20, "the drain predicate");
}

TEST_CASE("CopyEngine: a row spanning three covering lines walks its entries "
          "across slots", "[rtl][copy_engine]") {
    Eng e;
    const Desc dd = kLinearMultiLine;
    const auto want_lines = expected_lines(dd);
    const auto want_groups = expected_groups(dd);

    CE_CHECK(want_lines.size() == 6,
             "the scenario must cost three covering lines per row");
    CE_CHECK(want_groups.size() == 10,
             "the scenario must cost five write groups per row");

    push_desc(e, dd);
    e.run_until([&] { return e.comps.size() == 1; }, 900, "the descriptor");

    check_lines(e, want_lines);
    check_groups(e, want_groups);
}

TEST_CASE("CopyEngine: a row start does not mask a front row landing the same "
          "cycle", "[rtl][copy_engine]") {
    Eng e;
    const Desc dd = kLinearMultiLine;  // three covering lines per row, two rows
    e.slot_gate = true;                // the cache owns the slot unless told
    push_desc(e, dd);

    // Exactly three free slot cycles, which is exactly row 0's three covering
    // lines: the walker then has no way to start row 1 early, so the window
    // stays at ONE entry until the cycle chosen below.
    e.slot_free_budget = 3;
    e.run_until([&] { return e.issues.size() == 3; }, 200, "row 0's line reads");
    CE_CHECK(e.slot_free_budget == 0, "the free-cycle budget was not spent");
    const int64_t last_meta = e.last_meta_cycle();
    CE_CHECK(last_meta > e.cycle,
             "the scenario needs row 0's responses still in flight");
    e.slot_free_at = last_meta;

    // On `last_meta` two things land together: the front row's LAST response is
    // popped, and the walker starts row 1 (the one cycle on which the window
    // holds a single entry and a push arrives). The front row is ready, so the
    // formatter must prime from that cycle and present its first group two
    // cycles later -- the two entry reads, spent inside the grant's own acquire
    // latency. A readiness predicate that consulted the NEWEST row's unissued
    // count here would see row 1's two unissued lines and defer both by a cycle.
    e.run_until([&] { return !e.presents.empty(); }, 200, "the first group");
    CE_CHECK(e.issues.size() == 4,
             "the overlap cycle must produce exactly one further line read, got "
             + dec(static_cast<int64_t>(e.issues.size())) + " reads in total");
    CE_CHECK(e.present_cycles[0] == last_meta + 2,
             "first group presented on cycle " + dec(e.present_cycles[0]) +
                 ", want " + dec(last_meta + 2) + " (the response/row-start "
                 "overlap cycle plus the formatter's two priming reads)");

    // And the descriptor still completes with the identical record stream.
    e.slot_gate = false;
    e.dut.mem_rd_slot_staged = 0;
    e.run_until([&] { return e.comps.size() == 1; }, 900, "the descriptor");
    check_lines(e, expected_lines(dd));
    check_groups(e, expected_groups(dd));
}

TEST_CASE("CopyEngine: a TILE descriptor lands its chunks on the swizzled tile "
          "rows", "[rtl][copy_engine]") {
    Eng e;
    const Desc dd = kTile;
    const auto want_lines = expected_lines(dd);
    const auto want_groups = expected_groups(dd);

    push_desc(e, dd);
    e.run_until([&] { return e.comps.size() == 1; }, 600, "the descriptor");

    check_lines(e, want_lines);
    check_groups(e, want_groups);

    // The group's records must be spread over FOUR distinct destination rows —
    // the property the client write form exists to express and the dedicated
    // form could not (its shared-row broadcast carries one row per
    // presentation).
    std::vector<uint32_t> rows;
    for (uint32_t p = 0; p < kBanks; p++) {
        if ((e.presents[0][p] >> kRecValidBit) != 0) {
            rows.push_back(static_cast<uint32_t>(
                (e.presents[0][p] >> kRecRowLsb) & kRecRowMask));
        }
    }
    std::sort(rows.begin(), rows.end());
    rows.erase(std::unique(rows.begin(), rows.end()), rows.end());
    CE_CHECK(rows.size() == 4,
             "a TILE group spans " + dec(static_cast<int64_t>(rows.size())) +
                 " destination rows, want 4");
}

TEST_CASE("CopyEngine: an out-of-range destination word is dropped, not "
          "truncated", "[rtl][copy_engine]") {
    Eng e;
    const Desc dd = kLinearOob;
    const auto want_groups = expected_groups(dd);

    push_desc(e, dd);
    e.run_until([&] { return e.comps.size() == 1; }, 400, "the descriptor");

    check_groups(e, want_groups);
    CE_CHECK(e.presents.size() == 2,
             "want two groups for a 128-byte row");

    uint32_t valid_first = 0;
    uint32_t valid_second = 0;
    for (uint32_t p = 0; p < kBanks; p++) {
        if ((e.presents[0][p] >> kRecValidBit) != 0) valid_first++;
        if ((e.presents[1][p] >> kRecValidBit) != 0) valid_second++;
    }
    CE_CHECK(valid_first == kBanks,
             "the in-range group must present all sixteen records");
    CE_CHECK(valid_second == 8,
             "the straddling group must keep exactly its eight in-range words, "
             "got " + dec(valid_second));
}

TEST_CASE("CopyEngine: completions retire in FIFO arrival order across warps",
          "[rtl][copy_engine]") {
    Eng e;
    // Three descriptors from three warps, enqueued back to back. Arrival order
    // is the ONLY order completions may leave in (spec §4.6.2's RTL
    // obligation) — a CPWAIT imm > 0 release infers it and the functional
    // model shows no symptom if it breaks.
    const Desc a = kLinearSmall;                       // warp 1, 2 rows
    Desc b = kTile;                                    // warp 5, 4 rows
    Desc c = kLinearSmall;
    c.warp = 6;
    c.d = 0x1000u;
    c.g = 0x4000u;

    std::vector<Desc> ds{a, b, c};
    for (const Desc& dd : ds) push_desc(e, dd);

    e.run_until([&] { return e.comps.size() == 3; }, 1500, "three descriptors");

    for (size_t i = 0; i < ds.size(); i++) {
        CE_CHECK(e.comps[i].second == ds[i].warp,
                 "completion " + dec(static_cast<int64_t>(i)) + " carried warp " +
                     dec(e.comps[i].second) + ", want " + dec(ds[i].warp));
        if (i > 0) {
            CE_CHECK(e.comps[i].first > e.comps[i - 1].first,
                     "two completions fired on one cycle");
        }
    }

    std::vector<uint32_t> want_lines;
    std::vector<GroupRec> want_groups;
    for (const Desc& dd : ds) {
        const auto l = expected_lines(dd);
        want_lines.insert(want_lines.end(), l.begin(), l.end());
        const auto gr = expected_groups(dd);
        want_groups.insert(want_groups.end(), gr.begin(), gr.end());
    }
    // Ids cycle over the slot ring across the whole run, not per descriptor.
    CE_CHECK(e.issues.size() == want_lines.size(),
             "line-read count across three descriptors");
    for (size_t i = 0; i < want_lines.size(); i++) {
        CE_CHECK(e.issues[i].first == want_lines[i],
                 "line read " + dec(static_cast<int64_t>(i)) + " across "
                 "descriptors: got " + hex32(e.issues[i].first) + ", want " +
                     hex32(want_lines[i]));
    }
    check_groups(e, want_groups);
}

TEST_CASE("CopyEngine: the command FIFO fills and backpressures",
          "[rtl][copy_engine]") {
    Eng e;
    e.respond = false;  // nothing retires, so the queue only fills

    Desc dd = kLinearSmall;
    for (uint32_t i = 0; i < kFifoDepth; i++) {
        dd.warp = i % 8u;
        push_desc(e, dd);
    }
    e.run_until([&] { return e.dut.fifo_full_q != 0; }, 8,
                "the command FIFO to report full");
    CE_CHECK(e.dut.fifo_size_q == kFifoDepth,
             "fifo_size_q reads " + dec(e.dut.fifo_size_q) + ", want " +
                 dec(kFifoDepth));
    CE_CHECK((e.dut.fifo_pushes_q & 0x3Fu) == kFifoDepth,
             "fifo_pushes_q must count every committed push");
    CE_CHECK(e.dut.busy_q != 0, "a queued descriptor must read busy");
}

TEST_CASE("CopyEngine: line reads stop at the in-flight budget",
          "[rtl][copy_engine]") {
    Eng e;
    e.respond = false;  // no line ever returns, so no buffer is ever freed

    Desc dd = kLinearSmall;
    dd.r = 40;  // far more rows than the budget can hold
    push_desc(e, dd);
    e.step(120);

    CE_CHECK(e.issues.size() == kSlots,
             "issued " + dec(static_cast<int64_t>(e.issues.size())) +
                 " line reads with none returning, want exactly " +
                 dec(kSlots));
    CE_CHECK(e.presents.empty(),
             "no group may be presented while no row has landed");
    CE_CHECK(e.dut.eng_owned_q == 0 && e.acquires == 0,
             "the write-port grant must not be taken with no row ready");
}

TEST_CASE("CopyEngine: the shared read slot is yielded to the cache",
          "[rtl][copy_engine]") {
    Eng e;
    Desc dd = kLinearSmall;
    dd.r = 8;
    push_desc(e, dd);

    // The cache claims the slot on every cycle for a while: the engine takes
    // only what is left, so an idle window produces no request at all.
    for (int i = 0; i < 30; i++) {
        e.dut.mem_rd_slot_staged = 1;
        e.step();
    }
    CE_CHECK(e.issues.empty(),
             "a read was staged on a cycle the cache claimed the slot");

    e.dut.mem_rd_slot_staged = 0;
    e.run_until([&] { return e.comps.size() == 1; }, 900, "the descriptor");
    check_lines(e, expected_lines(dd));
    check_groups(e, expected_groups(dd));
}

TEST_CASE("CopyEngine: a draining SHST is never truncated",
          "[rtl][copy_engine]") {
    Eng e;
    const Desc dd = kLinearSmall;
    push_desc(e, dd);

    // The scratchpad reports a store mid-drain until well after the first row
    // has landed. The engine must wait rather than take the port from under it
    // (the acquire-only-when-idle check runs every cycle in check_invariants).
    e.dut.eng_wr_port_busy_q = 1;
    e.run_until([&] { return e.resp_pops >= 1; }, 200, "the first line");
    e.step(12);
    CE_CHECK(e.dut.eng_owned_q == 0 && e.presents.empty(),
             "the engine took the write ports over a draining store");

    e.dut.eng_wr_port_busy_q = 0;
    e.run_until([&] { return e.comps.size() == 1; }, 400, "the descriptor");
    check_groups(e, expected_groups(dd));
}

TEST_CASE("CopyEngine: a frozen cycle is not a cycle", "[rtl][copy_engine]") {
    Eng e;
    Desc dd = kLinearStraddle;
    dd.r = 4;
    push_desc(e, dd);

    // Freeze mid-burst: once a group has been presented, hold `stall` high for
    // a long window. Spec §4.6.2 puts the gate at the TOP of the unit, so the
    // frozen window must produce no response pop, no line issue, no
    // presentation and no completion — and the committed grant simply holds.
    e.run_until([&] { return !e.presents.empty(); }, 400, "the first group");

    const size_t issues_before = e.issues.size();
    const size_t presents_before = e.presents.size();
    const size_t comps_before = e.comps.size();
    const int64_t pops_before = e.resp_pops;
    const bool owned_before = e.dut.eng_owned_q != 0;

    e.dut.stall = 1;
    for (int i = 0; i < 40; i++) {
        e.step();
        CE_CHECK(e.issues.size() == issues_before,
                 "cycle " + dec(e.cycle) + ": a line read was staged while frozen");
        CE_CHECK(e.presents.size() == presents_before,
                 "cycle " + dec(e.cycle) + ": a group was presented while frozen");
        CE_CHECK(e.comps.size() == comps_before,
                 "cycle " + dec(e.cycle) + ": a completion fired while frozen");
        CE_CHECK(e.resp_pops == pops_before,
                 "cycle " + dec(e.cycle) + ": a response was popped while frozen");
        CE_CHECK((e.dut.eng_owned_q != 0) == owned_before,
                 "cycle " + dec(e.cycle) + ": the committed grant moved while frozen");
        CE_CHECK(e.dut.eng_cl_en == 0,
                 "cycle " + dec(e.cycle) + ": the client write enable rose while frozen");
    }
    e.dut.stall = 0;

    // The stall clears and the descriptor completes with the identical record
    // stream: a frozen cycle re-evaluates identically once it lifts.
    e.run_until([&] { return e.comps.size() == 1; }, 900, "the descriptor");
    check_lines(e, expected_lines(dd));
    check_groups(e, expected_groups(dd));
}

TEST_CASE("CopyEngine: an idle engine perturbs nothing", "[rtl][copy_engine]") {
    Eng e;
    // Spec §5.3.4's checkable property: with no descriptor queued the unit
    // stages no read, pops no head, and holds no grant — even while the
    // transport is presenting traffic that belongs to the cache.
    for (int i = 0; i < 40; i++) {
        e.dut.mem_resp_valid_q = 0;
        e.present();
        // A cache-range response head sitting at the front: the engine must
        // leave it alone.
        e.dut.mem_resp_valid_q = 1;
        e.dut.mem_resp_id_q = static_cast<uint8_t>(i % kNumMshrs);
        e.dut.eval();
        CE_CHECK(e.dut.mem_resp_pop == 0,
                 "cycle " + dec(e.cycle) + ": popped a cache-range head");
        e.sample();
        e.advance();
    }
    CE_CHECK(e.issues.empty() && e.presents.empty() && e.comps.empty(),
             "an idle engine produced traffic");
    CE_CHECK(e.dut.busy_q == 0, "an idle engine must not read busy");
    CE_CHECK(e.dut.eng_acquire == 0 && e.dut.eng_owned_q == 0,
             "an idle engine must not hold the write-port grant");
}

TEST_CASE("CopyEngine: reset returns the unit to its idle state",
          "[rtl][copy_engine]") {
    Eng e;
    Desc dd = kLinearStraddle;
    dd.r = 6;
    push_desc(e, dd);
    e.run_until([&] { return !e.presents.empty(); }, 400, "the first group");

    e.dut.rst_n = 0;
    e.step(4);
    e.dut.rst_n = 1;
    e.step();

    CE_CHECK(e.dut.busy_q == 0 && e.dut.fifo_size_q == 0,
             "reset left work behind");
    CE_CHECK(e.dut.eng_owned_q == 0 && e.dut.eng_acquire == 0,
             "reset left the write-port grant asserted");
    CE_CHECK(e.dut.mem_rd_req_valid_q == 0 && e.dut.comp_valid_q == 0,
             "reset left an output pulse asserted");

    // And the unit runs a fresh descriptor from scratch.
    e.beat_sched.clear();
    e.meta_sched.clear();
    e.meta_q.clear();
    e.next_beat_cycle = e.cycle;
    e.issues.clear();
    e.issue_cycles.clear();
    e.presents.clear();
    e.present_cycles.clear();
    e.comps.clear();
    e.resp_pops = 0;

    const Desc fresh = kLinearSmall;
    push_desc(e, fresh);
    e.run_until([&] { return e.comps.size() == 1; }, 400, "the fresh descriptor");
    check_lines(e, expected_lines(fresh));
    check_groups(e, expected_groups(fresh));
}
