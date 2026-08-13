// tb_copy_mem_smem_cluster — the END-TO-END FLAT-MEMORY SMOKE for
// rtl/core/copy_mem_smem_cluster.sv: the copy engine, the whole load/store unit
// (and the L1 and transport inside it) and the scratchpad in one simulation,
// real units throughout, against the shared `tb/mem_common/` Avalon slave model
// (spec §2.7, §4.6.2, §5.1–§5.3, §5.3.4, §5.6.1, §5.7).
//
// WHY THIS TB EXISTS. Two contracts that were TB-driven on both sides until now
// are closed here for the first time, and each is invisible to any cycle count:
//
//   * THE SHARED READ SLOT (§5.3.4). The cache and the engine are two clients of
//     one transport with no backward wire on the request. The engine's yield —
//     it stages only on cycles the cache did not — is the whole reason the
//     strict-priority mux inside `l1_cluster` never drops a request, and a
//     dropped request does not show up as a wrong number: it shows up as a line
//     buffer that waits forever. Nothing below this node can exercise it,
//     because nothing below it has two clients.
//   * THE SCRATCHPAD WRITE PORT (§5.7). The engine's grant is what `smem_unit`'s
//     store-pop gate reads. A grant taken from under a draining SHST truncates
//     it, and a truncated drain is wrong DATA in a bank row, not a cycle.
//
// THE REFERENCE IS THE DESCRIPTOR AND A FLAT BYTE ARRAY, never the DUT and never
// the simulator. `tb/copy_common/copy_ref.h` restates spec §2.7.2's address
// functions and §4.6.2's covering-line rule; this bench holds the external
// memory as bytes and the scratchpad as a word map, and reads the scratchpad
// back THROUGH THE SCRATCHPAD'S OWN SIMT LOAD PORT — so a copy word that landed
// in the wrong bank, the wrong row, or not at all is a wrong lane value.
//
// THE ADDRESS PLAN IS THE THING THAT MAKES THE REFERENCE SOUND. Four disjoint
// regions, so no comparison in this bench ever depends on an ordering §5.4
// declines to guarantee (in particular: an engine read racing a SIMT store to
// the same line is explicitly a software race, §2.7.3, and this bench does not
// create one):
//
//   external memory   COPY SOURCE   read by the engine, never written
//                     SIMT LOAD     read by SIMT loads, never written
//                     SIMT STORE    written by SIMT stores, never read
//   scratchpad        COPY DEST     written by descriptors, read back at the end
//                     SHST DEST     written by SIMT stores, read back at the end
//
// SCOPE. This is the mechanical composed smoke of rtl/CLAUDE.md
// § Test-authoring timing, taken while the copy engine's exploration window is
// open: end-to-end data plus the handshake invariants, checked every cycle.
// There is deliberately no cycle-relation suite, no SVA, no mutation arm and no
// lockstep here — the unit TBs pin each half's schedule (`tb/copy_engine/`,
// `tb/lsu_cluster/`, `tb/smem_unit/`), and the adversarial ladder is authored
// once against the settled shape.
//
// THE SOAK'S SEED IS OVERRIDABLE, on the `tb/l1_cluster/` precedent: the
// registered CTest runs the committed default so `ctest` is byte-for-byte
// reproducible, and `COPY_CLUSTER_SWEEP_SEED` (decimal or `0x`-prefixed)
// replaces it, turning one stream into a family of them. The seed in use is
// printed at the head of the scenario.
#include "catch.hpp"

#include "Vcopy_mem_smem_cluster.h"
#include "verilated.h"

#include "avalon_slave.h"
#include "copy_ref.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cerrno>
#include <cstdlib>
#include <deque>
#include <iostream>
#include <map>
#include <random>
#include <sstream>
#include <string>
#include <vector>

namespace {

using copy_ref::Desc;
using copy_ref::kBanks;
using copy_ref::kLineBytes;
using copy_ref::kNumMshrs;
using copy_ref::kSlots;
using rtl_tb::AvalonSlave;
using rtl_tb::FixedLatencyMode;
using rtl_tb::kBeats;

// The line's beat count is restated in two shared headers that cannot include
// each other (`copy_ref.h` serves a TB with no bus model). This is the one
// place both are visible, so it is where the equality is pinned.
static_assert(copy_ref::kBeats == static_cast<uint32_t>(rtl_tb::kBeats),
              "copy_ref::kBeats and rtl_tb::kBeats must restate one geometry");

// ---------------------------------------------------------------------------
// Geometry, restated from spec / the packages rather than read from the DUT
// ---------------------------------------------------------------------------
constexpr int kLanes = 32;                 // WARP_SIZE
constexpr int kEntryWords = 66;            // ceil(smem_pkg::FIFO_ENTRY_W / 32)
// smem_pkg::SIZE_WORDS, DERIVED from the reference's out-of-range bound so the
// bench's read-back guard and the descriptor expansion's clamp-tolerant drop
// cannot disagree about where the scratchpad ends.
constexpr uint32_t kSmemWords = copy_ref::kOobBytes / 4;

// External-memory window and its three regions (see THE ADDRESS PLAN).
constexpr uint32_t kMemBase = 0x0008'0000u;
constexpr uint32_t kMemBytes = 0x0004'0000u;
constexpr uint32_t kCopySrcBase = kMemBase;                 // 128 KB
constexpr uint32_t kCopySrcBytes = 0x0002'0000u;
constexpr uint32_t kLoadBase = kCopySrcBase + kCopySrcBytes;  // 64 KB
constexpr uint32_t kLoadBytes = 0x0001'0000u;
constexpr uint32_t kStoreBase = kLoadBase + kLoadBytes;       // 64 KB
constexpr uint32_t kStoreBytes = 0x0001'0000u;

// Scratchpad regions, in WORDS.
constexpr uint32_t kCopyDstWords = 4096;   // [0, 4096)
constexpr uint32_t kShstBaseWord = 4096;   // [4096, 6144)
constexpr uint32_t kShstWords = 2048;
// [6144, 8192) is left free: it is where the OOB descriptor's kept head lands,
// and nothing else writes it.

// The slave's fixed read latency, long enough that a SIMT miss issued behind a
// copy line is still in flight when the next command is presented.
constexpr int kReadDelay = 8;

uint64_t g_checks = 0;
#define CC_CHECK(cond, msg)                            \
    do {                                               \
        const bool cc_ok_ = static_cast<bool>(cond);   \
        g_checks++;                                    \
        INFO(msg);                                     \
        REQUIRE(cc_ok_);                               \
    } while (0)

std::string hex(uint32_t v) {
    std::ostringstream os;
    os << "0x" << std::hex << v;
    return os.str();
}

uint32_t sweep_seed(uint32_t dflt) {
    const char* env = std::getenv("COPY_CLUSTER_SWEEP_SEED");
    if (env == nullptr || *env == '\0') return dflt;
    // `strtoul` rather than `std::stoul`: the latter THROWS on a malformed value,
    // which would escape before the check written to report it and turn an
    // operator typo into an unexplained crash.
    const std::string text(env);
    char* end = nullptr;
    errno = 0;
    const unsigned long value = std::strtoul(text.c_str(), &end, 0);
    const bool ok = end != nullptr && *end == '\0' && end != text.c_str()
                    && errno == 0 && value <= 0xFFFF'FFFFul;
    CC_CHECK(ok, "COPY_CLUSTER_SWEEP_SEED=\"" << text
                 << "\" is not a 32-bit integer");
    return ok ? static_cast<uint32_t>(value) : dflt;
}

uint32_t seed_byte(uint32_t addr) {
    uint32_t x = addr * 0x9E37'79B1u;
    x ^= x >> 15;
    x *= 0x85EB'CA6Bu;
    x ^= x >> 13;
    return x & 0xFFu;
}

// ---------------------------------------------------------------------------
// The three stimulus shapes
// ---------------------------------------------------------------------------

// One global-memory operation at the LSU's dispatch face (§5.1).
struct Op {
    bool is_store = false;
    uint32_t warp = 0;
    uint32_t dest = 1;
    uint32_t mask = 0xFFFF'FFFFu;
    std::array<uint32_t, kLanes> base{};
    std::array<uint32_t, kLanes> stdata{};
    std::string what;
};

// What a load's writeback packet must carry (§5.2.1).
struct ExpectWb {
    uint32_t warp = 0;
    uint32_t dest = 0;
    uint32_t mask = 0;
    std::array<uint32_t, kLanes> word{};
    std::string what;
};

// One queued scratchpad access (one `smem_fifo_entry_t`, §5.7).
struct SmAccess {
    bool is_load = true;
    uint32_t warp = 0;
    uint32_t dest = 1;
    uint32_t mask = 0xFFFF'FFFFu;
    std::array<uint32_t, kLanes> word{};     // WORD indices
    std::array<uint32_t, kLanes> data{};
    std::string what;
};

struct ExpectSmWb {
    uint32_t warp = 0;
    uint32_t dest = 0;
    uint32_t mask = 0;
    std::array<uint32_t, kLanes> word{};
    std::string what;
};

// `smem_fifo_entry_t` is a packed struct, so its FIRST member occupies the most
// significant bits. Laid out from the least significant end (the packing
// `tb/smem_unit/` states):
//   st_data [1023:0], lane_addr [2047:1024], active_mask [2079:2048],
//   is_load [2080], dest [2085:2081], warp [2088:2086].
void pack_entry(const SmAccess& a, uint32_t* w) {
    for (int i = 0; i < kEntryWords; i++) w[i] = 0;
    for (int i = 0; i < kLanes; i++) {
        w[i] = a.data[static_cast<size_t>(i)];
        w[kLanes + i] = a.word[static_cast<size_t>(i)] << 2;  // a BYTE address
    }
    w[64] = a.mask;
    w[65] = (a.is_load ? 1u : 0u) | ((a.dest & 0x1Fu) << 1) |
            ((a.warp & 0x7u) << 6);
}

// ---------------------------------------------------------------------------
// The harness
// ---------------------------------------------------------------------------
class Bench {
public:
    Vcopy_mem_smem_cluster dut;
    AvalonSlave<Vcopy_mem_smem_cluster> slave;
    std::mt19937 rng;

    std::vector<uint8_t> phys_;  // the memory the slave serves
    std::vector<uint8_t> ref_;   // the architectural memory, in program order

    // The scratchpad reference: word index -> value, for every word this bench
    // has written (by descriptor or by SHST). Untouched words are never read
    // back, so the banks' power-up value never enters a comparison.
    std::map<uint32_t, uint32_t> smem_ref_;

    // Copy-engine work.
    std::deque<Desc> cp_q_;
    std::vector<uint32_t> cp_want_warps_;
    std::vector<uint32_t> cp_got_warps_;
    std::vector<uint32_t> cp_want_lines_;   // ordered, over the copy region
    std::vector<uint32_t> cp_got_lines_;

    // LSU work.
    std::deque<Op> lsu_q_;
    std::map<uint32_t, ExpectWb> await_wb_;   // key = warp*32 + dest
    uint64_t loads_checked_ = 0;
    uint64_t stores_issued_ = 0;

    // Scratchpad work.
    std::deque<SmAccess> sm_q_;
    std::deque<ExpectSmWb> sm_await_;
    uint64_t sm_loads_checked_ = 0;
    uint64_t sm_stores_issued_ = 0;

    // Coverage / invariant counters.
    uint64_t yield_cycles_ = 0;       // the cache staged while copy work existed
    uint64_t grant_over_queue_ = 0;   // the engine held the port with SHSTs queued
    uint64_t copy_reqs_ = 0;
    uint64_t resp_pops_ = 0;
    uint64_t present_cycles_ = 0;
    uint64_t simt_reads_ = 0;
    uint64_t simt_writes_ = 0;
    uint64_t yield_checks_ = 0;

    int64_t cycle_ = 0;
    int gap_pct_ = 0;      // dispatch-face idle density
    int sm_gap_pct_ = 0;   // scratchpad push idle density

    // FIXED-mode bus: every transaction takes the same known number of cycles,
    // which is what the directed scenarios want.
    explicit Bench(uint32_t seed)
        : slave(dut, FixedLatencyMode{kReadDelay}), rng(seed) {
        init(seed);
    }

    // STORM-mode bus: waitrequest, inter-beat gaps and read-latency jitter.
    // A separate constructor rather than a re-assignment, because the model
    // holds a reference to its master.
    Bench(uint32_t seed, int wait_pct, int gap_pct, int rd_latency)
        : slave(dut, seed, wait_pct, gap_pct, rd_latency), rng(seed) {
        init(seed);
    }

    void init(uint32_t seed) {
        (void)seed;
        phys_.resize(kMemBytes);
        for (uint32_t i = 0; i < kMemBytes; i++) {
            phys_[i] = static_cast<uint8_t>(seed_byte(kMemBase + i));
        }
        ref_ = phys_;
        slave.word_source = [this](uint32_t addr, int beat, int word) {
            return this->phys_word(addr + static_cast<uint32_t>(beat) * 32u
                                   + static_cast<uint32_t>(word) * 4u);
        };
        idle_inputs();
        slave.quiesce_inputs();
        reset_pulse(4);
    }

    // ---- memory helpers ----------------------------------------------------
    uint8_t& phys_at(uint32_t addr) {
        return phys_[static_cast<size_t>(addr - kMemBase)];
    }
    uint8_t& ref_at(uint32_t addr) {
        return ref_[static_cast<size_t>(addr - kMemBase)];
    }
    uint32_t phys_word(uint32_t addr) {
        uint32_t v = 0;
        for (int b = 0; b < 4; b++) {
            v |= static_cast<uint32_t>(phys_at(addr + static_cast<uint32_t>(b)))
                 << (8 * b);
        }
        return v;
    }
    uint32_t ref_word(uint32_t addr) {
        uint32_t v = 0;
        for (int b = 0; b < 4; b++) {
            v |= static_cast<uint32_t>(ref_at(addr + static_cast<uint32_t>(b)))
                 << (8 * b);
        }
        return v;
    }
    bool memory_matches() const { return phys_ == ref_; }

    // The engine's source image, as a WORD address — the reference's
    // `WordSource`. The copy source region is never written, so this is the
    // seeded image and stays a pure function.
    uint32_t src_word(uint32_t word_addr) {
        return phys_word(word_addr * 4u);
    }

    // ---- reset -------------------------------------------------------------
    void reset_pulse(int cycles) {
        dut.rst_n = 0;
        dut.clk = 0;
        dut.eval();
        for (int i = 0; i < cycles; i++) {
            CC_CHECK(dut.avl_read == 0 && dut.avl_write == 0,
                     "reset cycle " << i << ": the Avalon command face moved");
            CC_CHECK(dut.obs_eng_cl_en == 0 && dut.obs_eng_owned_q == 0,
                     "reset cycle " << i << ": the write-port grant was held");
            CC_CHECK(dut.obs_copy_rd_req_valid_q == 0,
                     "reset cycle " << i << ": a copy read request stood");
            dut.clk = 1;
            dut.eval();
            dut.clk = 0;
            dut.eval();
        }
        dut.rst_n = 1;
        dut.eval();
    }

    // ---- idle / poison -----------------------------------------------------
    void idle_inputs() {
        poison_op();
        poison_acc();
        dut.cp_stall = 0;
        dut.s_entry_free_q = 1;
        dut.wbr_accept = 0;
        dut.sm_fifo_push = 0;
        for (int i = 0; i < kEntryWords; i++) dut.sm_fifo_entry[i] = 0;
        dut.sm_wb_take = 0;
        // No tensor streamer in this node: its whole read edge is the harness's
        // and is held inert, so the engine's write grant is the only claim on
        // the scratchpad besides the SIMT queue's.
        dut.sm_strm_rd_en = 0;
        dut.sm_strm_rd_addr = 0;
        dut.sm_strm_owned_q = 0;
        dut.sm_strm_acquire = 0;
    }

    // Every `op_*` field driven to a value no scenario uses, so a unit that read
    // one outside its contracted window builds a record that cannot match.
    void poison_op() {
        dut.op_valid_q = 0;
        dut.op_warp_q = 0x5;
        dut.op_dest_q = 0x15;
        dut.op_is_store_q = 1;
        dut.op_is_shared_q = 1;
        dut.op_size_q = 0x3;
        dut.op_signed_q = 1;
        dut.op_mask_q = 0xDEAD'BEEFu;
        dut.op_imm_q = 0xBAD0'BAD0u;
        for (int l = 0; l < kLanes; l++) {
            dut.op_base_q[l] = 0xDEAD'0000u + static_cast<uint32_t>(l);
            dut.op_stdata_q[l] = 0xBEEF'0000u + static_cast<uint32_t>(l);
        }
    }

    void poison_acc() {
        dut.cp_acc_valid_q = 0;
        dut.cp_acc_warp_q = 0x7;
        dut.cp_acc_g_q = 0xDEAD'0000u;
        dut.cp_acc_d_q = 0xBEEF'0000u;
        dut.cp_acc_s_q = 0xF00D'0000u;
        dut.cp_acc_l_q = 0xFFFCu;
        dut.cp_acc_r_q = 0xFFFu;
        dut.cp_acc_mode_q = 0xF;
    }

    // ---- work submission ---------------------------------------------------
    // A descriptor's spec expansion is recorded at SUBMISSION, in submission
    // order, which is the order the command FIFO retires them — so a later
    // descriptor overwriting an earlier one's scratchpad words is expressed
    // correctly by applying them in this order.
    void submit(const Desc& dd) {
        std::string err;
        copy_ref::expected_groups(dd, [this](uint32_t w) {
            return this->src_word(w);
        }, &err);
        CC_CHECK(err.empty(), "the bench built an illegal descriptor: " << err);
        const std::vector<uint32_t> lines = copy_ref::expected_lines(dd);
        cp_want_lines_.insert(cp_want_lines_.end(), lines.begin(), lines.end());
        copy_ref::apply_to_scratchpad(dd, [this](uint32_t w) {
            return this->src_word(w);
        }, smem_ref_);
        cp_want_warps_.push_back(dd.warp);
        cp_q_.push_back(dd);
    }

    void submit(const Op& op) {
        if (op.is_store) {
            // Program order: the store's lanes are applied in ascending order,
            // and this bench never builds a same-byte collision.
            for (int l = 0; l < kLanes; l++) {
                if (((op.mask >> l) & 1u) == 0u) continue;
                const uint32_t addr = op.base[static_cast<size_t>(l)];
                for (int b = 0; b < 4; b++) {
                    ref_at(addr + static_cast<uint32_t>(b)) =
                        static_cast<uint8_t>(op.stdata[static_cast<size_t>(l)]
                                             >> (8 * b));
                }
            }
            stores_issued_++;
        }
        lsu_q_.push_back(op);
    }

    void submit(const SmAccess& a) {
        if (a.is_load) {
            ExpectSmWb e;
            e.warp = a.warp;
            e.dest = a.dest;
            e.mask = a.mask;
            for (int l = 0; l < kLanes; l++) {
                uint32_t want = 0;
                if (((a.mask >> l) & 1u) != 0u) {
                    const uint32_t w = a.word[static_cast<size_t>(l)];
                    const auto it = smem_ref_.find(w);
                    CC_CHECK(it != smem_ref_.end() || w >= kSmemWords,
                             a.what << ": lane " << l << " reads scratchpad word "
                             << w << ", which this bench never wrote — the "
                             "read-back would compare against a power-up value");
                    if (it != smem_ref_.end()) want = it->second;
                }
                e.word[static_cast<size_t>(l)] = want;
            }
            e.what = a.what;
            sm_await_.push_back(e);
        } else {
            for (int l = 0; l < kLanes; l++) {
                if (((a.mask >> l) & 1u) == 0u) continue;
                const uint32_t w = a.word[static_cast<size_t>(l)];
                if (w >= kSmemWords) continue;   // dropped, no fault
                smem_ref_[w] = a.data[static_cast<size_t>(l)];
            }
            sm_stores_issued_++;
        }
        sm_q_.push_back(a);
    }

    // ---- the clock ---------------------------------------------------------
    void tick() {
        drive_dispatch();
        drive_wbr_accept();
        drive_copy_accept();
        drive_smem();
        slave.drive();
        dut.eval();
        observe();
        dut.clk = 1;
        dut.eval();
        slave.post_edge();
        dut.clk = 0;
        dut.eval();
        cycle_++;
        prev_slot_staged_ = slot_staged_now_;
        prev_rst_n_ = dut.rst_n != 0;
    }

    void run(int cycles) {
        for (int i = 0; i < cycles; i++) tick();
    }

    // Everything this bench knows about is finished, on all three faces, and
    // the bus is empty.
    bool quiet() const {
        return cp_q_.empty() && cp_got_warps_.size() == cp_want_warps_.size()
               && dut.cp_busy_q == 0
               && lsu_q_.empty() && !lsu_holding_ && await_wb_.empty()
               && dut.st_idle != 0
               && sm_q_.empty() && sm_await_.empty()
               && dut.sm_fifo_size_q == 0 && dut.sm_store_path_quiescent_q != 0
               && dut.avl_read == 0 && dut.avl_write == 0
               && slave.rd_jobs.empty();
    }

    void settle(const char* what, int budget = 30000) {
        for (int i = 0; i < budget; i++) {
            if (quiet()) {
                // The write network's WNET_LAT flight plus a margin: a group
                // presented on the last busy cycle reaches the bank ports two
                // cycles later, so a read-back issued before this would race it.
                run(8);
                return;
            }
            tick();
        }
        CC_CHECK(false, "timed out after " << budget << " cycles waiting for "
                 << what << ": descs_queued=" << cp_q_.size()
                 << " comps=" << cp_got_warps_.size() << "/"
                 << cp_want_warps_.size()
                 << " cp_busy=" << int(dut.cp_busy_q)
                 << " lsu_queued=" << lsu_q_.size()
                 << " wb_owed=" << await_wb_.size()
                 << " st_idle=" << int(dut.st_idle)
                 << " sm_queued=" << sm_q_.size()
                 << " sm_wb_owed=" << sm_await_.size());
    }

    // ---- end-of-scenario checks -------------------------------------------
    // The engine's covering line reads, as an ORDERED list at the Avalon face.
    // Reads leave the transport in arrival order, so the copy-region
    // subsequence of the bus's reads is exactly the engine's own issue order —
    // and a request the read-slot mux dropped is a missing entry here (as well
    // as a descriptor that never completes).
    void check_copy_reads() {
        CC_CHECK(cp_got_lines_.size() == cp_want_lines_.size(),
                 "copy-region read count: got " << cp_got_lines_.size()
                 << ", want " << cp_want_lines_.size()
                 << " (spec §4.6.2's covering lines, no reuse)");
        const size_t n = std::min(cp_got_lines_.size(), cp_want_lines_.size());
        for (size_t i = 0; i < n; i++) {
            CC_CHECK(cp_got_lines_[i] == cp_want_lines_[i],
                     "copy-region read " << i << ": got line "
                     << hex(cp_got_lines_[i]) << ", want "
                     << hex(cp_want_lines_[i]));
        }
    }

    void check_completions() {
        CC_CHECK(cp_got_warps_.size() == cp_want_warps_.size(),
                 "completion count: got " << cp_got_warps_.size() << ", want "
                 << cp_want_warps_.size());
        const size_t n = std::min(cp_got_warps_.size(), cp_want_warps_.size());
        for (size_t i = 0; i < n; i++) {
            CC_CHECK(cp_got_warps_[i] == cp_want_warps_[i],
                     "completion " << i << " carried warp " << cp_got_warps_[i]
                     << ", want " << cp_want_warps_[i]
                     << " (spec §4.6.2: strictly FIFO arrival order)");
        }
    }

    // Reads a list of scratchpad WORDS back through the SIMT load port and
    // compares every lane. Lanes beyond the list repeat its last word, which is
    // a legal (duplicate-word) load and costs only a slower service path.
    void read_back(const std::vector<uint32_t>& words, uint32_t warp,
                   uint32_t dest, const std::string& what) {
        CC_CHECK(!words.empty(), what << ": empty read-back");
        for (size_t i = 0; i < words.size(); i += kLanes) {
            SmAccess a;
            a.is_load = true;
            a.warp = warp;
            a.dest = dest;
            a.mask = 0xFFFF'FFFFu;
            for (int l = 0; l < kLanes; l++) {
                const size_t k = i + static_cast<size_t>(l);
                a.word[static_cast<size_t>(l)] =
                    words[k < words.size() ? k : words.size() - 1];
            }
            a.what = what + " [" + std::to_string(i) + "]";
            submit(a);
        }
    }

    // Every scratchpad word this bench believes it wrote, in ascending order.
    std::vector<uint32_t> written_words(uint32_t lo, uint32_t hi) const {
        std::vector<uint32_t> out;
        for (const auto& kv : smem_ref_) {
            if (kv.first >= lo && kv.first < hi) out.push_back(kv.first);
        }
        return out;
    }

    bool lsu_holding_ = false;

    // Forgets everything the Avalon monitor has seen so far. Used only by the
    // reset scenario: a reset discards the run before it rather than resuming
    // it, so the bench's view of the bus is discarded with the DUT's.
    void discard_bus_history() {
        bus_seen_ = slave.accepted.size();
        wr_beat_ = 0;
    }

private:
    Op lsu_cur_;
    int64_t lsu_present_cycle_ = -1;
    int wbr_wait_ = -1;
    bool slot_staged_now_ = false;
    bool prev_slot_staged_ = false;
    bool prev_rst_n_ = false;
    size_t bus_seen_ = 0;
    int wr_beat_ = 0;
    uint32_t wr_addr_ = 0;

    // ---- the dispatch face (§5.1's contracts, honored not probed) -----------
    void drive_fields(const Op& op) {
        dut.op_warp_q = static_cast<uint8_t>(op.warp);
        dut.op_dest_q = static_cast<uint8_t>(op.dest);
        dut.op_is_store_q = op.is_store ? 1 : 0;
        dut.op_is_shared_q = 0;
        dut.op_size_q = 2;      // word accesses throughout
        dut.op_signed_q = 0;
        dut.op_mask_q = op.mask;
        dut.op_imm_q = 0;
        for (int l = 0; l < kLanes; l++) {
            dut.op_base_q[l] = op.base[static_cast<size_t>(l)];
            dut.op_stdata_q[l] = op.stdata[static_cast<size_t>(l)];
        }
    }

    void drive_dispatch() {
        if (lsu_holding_) {
            dut.op_valid_q = 0;
            if (cycle_ > lsu_present_cycle_ && dut.lsu_busy_q == 0) {
                lsu_holding_ = false;
            } else {
                return;
            }
        }
        if (lsu_q_.empty()) {
            poison_op();
            return;
        }
        if (gap_pct_ > 0 && static_cast<int>(rng() % 100u) < gap_pct_) {
            poison_op();
            return;
        }
        lsu_cur_ = lsu_q_.front();
        lsu_q_.pop_front();
        if (!lsu_cur_.is_store) {
            ExpectWb e;
            e.warp = lsu_cur_.warp;
            e.dest = lsu_cur_.dest;
            e.mask = lsu_cur_.mask;
            for (int l = 0; l < kLanes; l++) {
                e.word[static_cast<size_t>(l)] =
                    ((lsu_cur_.mask >> l) & 1u) != 0u
                        ? ref_word(lsu_cur_.base[static_cast<size_t>(l)])
                        : 0u;
            }
            e.what = lsu_cur_.what;
            const uint32_t key = lsu_cur_.warp * 32u + lsu_cur_.dest;
            CC_CHECK(await_wb_.find(key) == await_wb_.end(),
                     "cycle " << cycle_ << ": warp " << lsu_cur_.warp
                     << " already has an outstanding load to x" << lsu_cur_.dest
                     << ", which §8's WAW gate forbids");
            await_wb_[key] = e;
        }
        drive_fields(lsu_cur_);
        dut.op_valid_q = 1;
        lsu_present_cycle_ = cycle_;
        lsu_holding_ = true;
    }

    void drive_wbr_accept() {
        dut.wbr_accept = 0;
        if (dut.wbr_valid_q == 0) {
            wbr_wait_ = -1;
            return;
        }
        if (wbr_wait_ < 0) wbr_wait_ = static_cast<int>(rng() % 3u);
        if (wbr_wait_ > 0) {
            wbr_wait_--;
            return;
        }
        dut.wbr_accept = 1;
    }

    // ---- the descriptor accept face (§4.6.2, PROVISIONAL) ------------------
    void drive_copy_accept() {
        poison_acc();
        if (cp_q_.empty() || dut.cp_fifo_full_q != 0) return;
        const Desc& dd = cp_q_.front();
        dut.cp_acc_valid_q = 1;
        dut.cp_acc_warp_q = static_cast<uint8_t>(dd.warp);
        dut.cp_acc_g_q = dd.g;
        dut.cp_acc_d_q = dd.d;
        dut.cp_acc_s_q = dd.s;
        dut.cp_acc_l_q = static_cast<uint16_t>(dd.l);
        dut.cp_acc_r_q = static_cast<uint16_t>(dd.r);
        dut.cp_acc_mode_q = static_cast<uint8_t>(dd.mode);
        cp_q_.pop_front();
    }

    // ---- the scratchpad's SIMT push and writeback faces (§5.7) -------------
    void drive_smem() {
        dut.sm_fifo_push = 0;
        for (int i = 0; i < kEntryWords; i++) dut.sm_fifo_entry[i] = 0;
        dut.sm_wb_take = 0;

        if (!sm_q_.empty() && dut.sm_fifo_full_q == 0
            && !(sm_gap_pct_ > 0
                 && static_cast<int>(rng() % 100u) < sm_gap_pct_)) {
            dut.sm_fifo_push = 1;
            pack_entry(sm_q_.front(), &dut.sm_fifo_entry[0]);
            sm_q_.pop_front();
        }
        if (dut.sm_wb_valid_q != 0) dut.sm_wb_take = 1;
    }

    // ---- per-cycle observation --------------------------------------------
    void observe() {
        check_invariants();

        if (dut.wbr_valid_q) check_writeback();
        if (dut.sm_wb_valid_q) check_smem_writeback();

        if (dut.cp_comp_valid_q) cp_got_warps_.push_back(dut.cp_comp_warp_q);

        slave.observe();
        if (!slave.error.empty()) CC_CHECK(false, slave.error);
        drain_bus();
    }

    // The handshake invariants this composition exists to close, checked on
    // every cycle of every scenario rather than in one scenario of their own.
    void check_invariants() {
        slot_staged_now_ = dut.obs_copy_rd_slot_staged != 0;
        if (slot_staged_now_ && (dut.cp_busy_q != 0)) yield_cycles_++;

        // THE YIELD TERM IS A RE-DERIVATION, PINNED HERE. `l1_cluster` rebuilds
        // the cache's staging decision from two exported MSHR ports; `l1_mshr`
        // flops its own private copy of the same expression into the request
        // slot. Nothing in either module holds them equal, so the equality is
        // checked directly: this cycle's cache request IS last cycle's yield.
        // An `l1_mshr` staging change that did not move the cluster term with
        // it lands here rather than as a silently lost copy read.
        //
        // Skipped across reset: the flop is reset-cleared while the
        // combinational term is not, so the two legally differ on the cycle a
        // reset takes effect.
        if (dut.rst_n != 0 && prev_rst_n_) {
            yield_checks_++;
            CC_CHECK((dut.obs_l1_rd_req_valid_q != 0) == prev_slot_staged_,
                     "cycle " << cycle_ << ": the cache's request slot reads "
                     << int(dut.obs_l1_rd_req_valid_q) << " where its staging "
                     "decision last cycle was " << (prev_slot_staged_ ? 1 : 0)
                     << " — `l1_cluster`'s yield term no longer re-derives "
                     "`l1_mshr`'s `rd_req_valid_q` (spec §5.3.4)");
        }

        if (dut.obs_copy_rd_req_valid_q) {
            copy_reqs_++;
            // THE NO-DOUBLE-CLAIM INVARIANT. A copy request stands only on a
            // cycle the cache did not stage one the cycle before — which is
            // exactly what makes the strict-priority mux inside `l1_cluster`
            // unable to drop it.
            CC_CHECK(!prev_slot_staged_,
                     "cycle " << cycle_ << ": the engine presented a read on a "
                     "cycle the cache had staged one — the slot mux would have "
                     "dropped it (spec §5.3.4)");
            CC_CHECK(dut.obs_copy_rd_req_id_q >= kNumMshrs
                         && dut.obs_copy_rd_req_id_q < kNumMshrs + kSlots,
                     "cycle " << cycle_ << ": a copy read carried id "
                     << int(dut.obs_copy_rd_req_id_q)
                     << ", outside [" << kNumMshrs << ", "
                     << (kNumMshrs + kSlots) << ")");
        }
        if (dut.obs_copy_resp_pop) {
            resp_pops_++;
            // ID-RANGE DISJOINTNESS. The cache leaves a copy-range head alone
            // and the engine pops exactly those, which is what lets the two
            // pops be ORed with no arbiter.
            CC_CHECK(dut.obs_copy_resp_valid_q != 0,
                     "cycle " << cycle_ << ": popped an absent response head");
            CC_CHECK(dut.obs_copy_resp_id_q >= kNumMshrs,
                     "cycle " << cycle_ << ": the engine popped head id "
                     << int(dut.obs_copy_resp_id_q)
                     << ", which belongs to the cache");
        }
        if (dut.obs_eng_cl_en) {
            present_cycles_++;
            CC_CHECK(dut.obs_eng_owned_q != 0,
                     "cycle " << cycle_ << ": a group was presented to the "
                     "scratchpad without the committed grant (spec §5.7)");
        }
        if (dut.obs_eng_acquire) {
            // NEVER TRUNCATE A DRAINING SHST.
            CC_CHECK(dut.obs_eng_wr_port_busy_q == 0,
                     "cycle " << cycle_ << ": the write-port grant was acquired "
                     "over a draining SHST (spec §5.7)");
            CC_CHECK(dut.obs_eng_owned_q == 0,
                     "cycle " << cycle_ << ": acquire asserted while the grant "
                     "was already held");
        }
        if (dut.obs_eng_owned_q && dut.sm_fifo_size_q != 0) {
            grant_over_queue_++;
        }
    }

    void check_writeback() {
        const uint32_t key = dut.wbr_warp_q * 32u + dut.wbr_dest_q;
        const auto it = await_wb_.find(key);
        CC_CHECK(it != await_wb_.end(),
                 "cycle " << cycle_ << ": warp " << int(dut.wbr_warp_q)
                 << " requested a writeback to x" << int(dut.wbr_dest_q)
                 << " with no such load outstanding");
        if (it == await_wb_.end()) return;
        const ExpectWb& e = it->second;
        CC_CHECK(dut.wbr_mask_q == e.mask,
                 "cycle " << cycle_ << ": " << e.what << " wrote back mask "
                 << hex(dut.wbr_mask_q) << ", want " << hex(e.mask));
        for (int l = 0; l < kLanes; l++) {
            if (((e.mask >> l) & 1u) == 0u) continue;
            CC_CHECK(dut.wbr_data_q[l] == e.word[static_cast<size_t>(l)],
                     "cycle " << cycle_ << ": " << e.what << " lane " << l
                     << " wrote back " << hex(dut.wbr_data_q[l]) << ", want "
                     << hex(e.word[static_cast<size_t>(l)])
                     << " — a cache fill and a copy line share the transport, "
                        "and only one of them may end up in this lane");
        }
        if (dut.wbr_accept) {
            loads_checked_++;
            await_wb_.erase(it);
        }
    }

    void check_smem_writeback() {
        CC_CHECK(!sm_await_.empty(),
                 "cycle " << cycle_ << ": the scratchpad presented a writeback "
                 "with no load outstanding");
        if (sm_await_.empty()) return;
        const ExpectSmWb& e = sm_await_.front();
        CC_CHECK(dut.sm_wb_warp_q == e.warp && dut.sm_wb_dest_q == e.dest,
                 "cycle " << cycle_ << ": " << e.what << " came back as warp "
                 << int(dut.sm_wb_warp_q) << " x" << int(dut.sm_wb_dest_q)
                 << ", want warp " << e.warp << " x" << e.dest);
        for (int l = 0; l < kLanes; l++) {
            if (((e.mask >> l) & 1u) == 0u) continue;
            CC_CHECK(dut.sm_wb_data_q[l] == e.word[static_cast<size_t>(l)],
                     "cycle " << cycle_ << ": " << e.what << " lane " << l
                     << " read " << hex(dut.sm_wb_data_q[l]) << ", want "
                     << hex(e.word[static_cast<size_t>(l)])
                     << " — the byte-exact landing of a copy row or an SHST");
        }
        sm_loads_checked_++;
        sm_await_.pop_front();
    }

    // ---- the Avalon face ---------------------------------------------------
    void drain_bus() {
        while (bus_seen_ < slave.accepted.size()) {
            const rtl_tb::AcceptedBeat& beat = slave.accepted[bus_seen_++];
            if (beat.is_read) {
                CC_CHECK(beat.burstcount == static_cast<uint32_t>(kBeats),
                         "cycle " << cycle_ << ": a read burst at "
                         << hex(beat.addr) << " asked for " << beat.burstcount
                         << " beats, not " << kBeats);
                if (beat.addr >= kCopySrcBase
                    && beat.addr < kCopySrcBase + kCopySrcBytes) {
                    cp_got_lines_.push_back(beat.addr / kLineBytes);
                } else {
                    CC_CHECK(beat.addr >= kLoadBase
                                 && beat.addr < kStoreBase + kStoreBytes,
                             "cycle " << cycle_ << ": a read reached the bus at "
                             << hex(beat.addr) << ", which is in no region this "
                             "bench uses");
                    simt_reads_++;
                }
                continue;
            }
            if (wr_beat_ == 0) wr_addr_ = beat.addr;
            CC_CHECK(beat.addr == wr_addr_,
                     "cycle " << cycle_ << ": write beat " << wr_beat_
                     << " of a burst moved from " << hex(wr_addr_) << " to "
                     << hex(beat.addr));
            CC_CHECK(wr_addr_ >= kStoreBase
                         && wr_addr_ < kStoreBase + kStoreBytes,
                     "cycle " << cycle_ << ": a write burst reached the bus at "
                     << hex(wr_addr_) << ", outside the SIMT store region — the "
                     "copy engine is READ-ONLY on this port (spec §4.6.2)");
            for (int j = 0; j < 32; j++) {
                if (((beat.byteenable >> j) & 1u) == 0u) continue;
                const int idx = wr_beat_ * 32 + j;
                const uint8_t byte = static_cast<uint8_t>(
                    beat.wdata[static_cast<size_t>(j / 4)] >> (8 * (j % 4)));
                phys_at(wr_addr_ + static_cast<uint32_t>(idx)) = byte;
            }
            if (++wr_beat_ == kBeats) {
                wr_beat_ = 0;
                simt_writes_++;
            }
        }
    }
};

// ---------------------------------------------------------------------------
// Stimulus builders
// ---------------------------------------------------------------------------

// A fully coalesced 32-lane word load: lane l reads `base + 4l`, so the warp
// spans one 128-byte line.
Op word_load(uint32_t base, uint32_t warp, uint32_t dest,
             const std::string& what) {
    Op op;
    op.is_store = false;
    op.warp = warp;
    op.dest = dest;
    op.what = what;
    for (int l = 0; l < kLanes; l++) {
        op.base[static_cast<size_t>(l)] = base + static_cast<uint32_t>(l) * 4u;
    }
    return op;
}

Op word_store(uint32_t base, uint32_t warp, uint32_t seed,
              const std::string& what) {
    Op op;
    op.is_store = true;
    op.warp = warp;
    op.dest = 0;
    op.what = what;
    for (int l = 0; l < kLanes; l++) {
        op.base[static_cast<size_t>(l)] = base + static_cast<uint32_t>(l) * 4u;
        op.stdata[static_cast<size_t>(l)] =
            seed ^ (0x5177'0000u + static_cast<uint32_t>(l));
    }
    return op;
}

// A 32-lane scratchpad store over consecutive words from `word_base`.
SmAccess shst(uint32_t word_base, uint32_t warp, uint32_t seed,
              const std::string& what) {
    SmAccess a;
    a.is_load = false;
    a.warp = warp;
    a.dest = 0;
    a.what = what;
    for (int l = 0; l < kLanes; l++) {
        a.word[static_cast<size_t>(l)] = word_base + static_cast<uint32_t>(l);
        a.data[static_cast<size_t>(l)] =
            seed ^ (0x5348'0000u + static_cast<uint32_t>(l));
    }
    return a;
}

// The descriptors the scenarios share. Each is legal by spec §2.7.2, and each
// row fits the line-buffer file (`copy_engine`'s L <= 900 input contract).

// LINEAR, unaligned source: each row starts three words into its line and spans
// two covering lines, so every group straddles two line-buffer entries.
const Desc kLinearStraddle{/*warp*/ 2, /*g*/ kCopySrcBase + 0x100Cu,
                           /*d*/ 0x400u, /*s*/ 200u, /*l*/ 128u, /*r*/ 3u,
                           /*mode*/ 0u};

// TILE: L = 64 puts one group per row and spreads it over four swizzled tile
// rows. The source offset alternates the entry-start parity between rows.
const Desc kTile{/*warp*/ 5, /*g*/ kCopySrcBase + 0x810u, /*d*/ 0x2000u,
                 /*s*/ 64u, /*l*/ 64u, /*r*/ 4u, /*mode*/ 1u};

// LINEAR straddling the top of the scratchpad: the row's last words fall out of
// range and must be DROPPED, not truncated into a live row (spec §5.7).
const Desc kLinearOob{/*warp*/ 3, /*g*/ kCopySrcBase + 0x3000u,
                      /*d*/ 32768u - 96u, /*s*/ 128u, /*l*/ 128u, /*r*/ 1u,
                      /*mode*/ 0u};

// LINEAR, three covering lines per row: the entry walk crosses two slot
// boundaries.
const Desc kLinearMultiLine{/*warp*/ 4, /*g*/ kCopySrcBase + 0x2004u,
                            /*d*/ 0x100u, /*s*/ 512u, /*l*/ 320u, /*r*/ 2u,
                            /*mode*/ 0u};

// LINEAR, ONE covering line per row, starting in that line's UPPER half. This
// is the shape in which the row's first line-buffer entry IS the entry the
// line's LAST BEAT writes, and in which the transport presents that beat and
// the response-metadata head on the SAME cycle — so an engine that primed its
// buffer read off the pop would read the entry pre-write and land the row's
// upper words as zeros. Only a composition with the real transport in it puts
// those two events on one cycle.
const Desc kLinearHighHalf{/*warp*/ 6, /*g*/ kCopySrcBase + 0x105Cu,
                           /*d*/ 0xC00u, /*s*/ 128u, /*l*/ 32u, /*r*/ 3u,
                           /*mode*/ 0u};

}  // namespace

TEST_CASE("CopyCluster: LINEAR and TILE descriptors land byte-exact in the "
          "scratchpad", "[rtl][copy_mem_smem_cluster]") {
    Bench b(0x00C0'FFEEu);

    b.submit(kLinearStraddle);   // a mid-line source offset
    b.submit(kLinearMultiLine);
    b.submit(kLinearHighHalf);   // the last-beat / first-entry-read coincidence
    b.submit(kTile);
    b.submit(kLinearOob);        // the OOB-clamped tail
    b.settle("five descriptors");

    b.check_copy_reads();
    b.check_completions();

    // Every word the five descriptors wrote, read back through the scratchpad's
    // own SIMT load port. A TILE descriptor's words are scattered across bank
    // rows, so the read-back names them individually rather than sweeping a
    // range — which is also what makes the OOB descriptor's dropped tail a
    // checkable absence rather than an untested clause.
    const uint32_t want_words = (128u / 4u) * 3u    // kLinearStraddle
                              + (320u / 4u) * 2u    // kLinearMultiLine
                              + (32u / 4u) * 3u     // kLinearHighHalf
                              + (64u / 4u) * 4u     // kTile
                              + (96u / 4u);         // kLinearOob, tail dropped
    const std::vector<uint32_t> words = b.written_words(0, kSmemWords);
    CC_CHECK(words.size() == want_words,
             "the five descriptors must write " << want_words
             << " scratchpad words, the reference says " << words.size());
    b.read_back(words, 1, 7, "the five descriptors' scratchpad image");
    b.settle("the read-back");

    CC_CHECK(b.sm_loads_checked_ > 0, "no read-back completed");
    CC_CHECK(b.simt_writes_ == 0,
             "the copy path wrote to external memory, which it may not");
}

TEST_CASE("CopyCluster: copy traffic and SIMT load misses share the read slot",
          "[rtl][copy_mem_smem_cluster]") {
    Bench b(0x1234'5678u);
    b.gap_pct_ = 10;

    b.submit(kLinearStraddle);
    b.submit(kLinearMultiLine);
    // Sixteen cold misses, each its own line, interleaved with the copy's
    // covering-line reads on the one shared slot. The destinations walk so no
    // warp ever has two outstanding loads to one register (§8's WAW gate).
    for (uint32_t i = 0; i < 16; i++) {
        b.submit(word_load(kLoadBase + i * 512u, i % 8u, 1u + (i / 8u),
                           "concurrent load " + std::to_string(i)));
    }
    // Four SAME-LINE pairs, each pair issued back to back so the second reaches
    // the MSHR file while the first is still in flight and CHAINS as a
    // secondary. That is what makes `l1_mshr`'s same-line comparator (its
    // `tail_hit` / the cluster's `ms_alloc_merge`) live: without a chained
    // allocate, the yield-term equality above holds for both the correct term
    // and one that dropped the merge factor, and the guard would be vacuous on
    // half of what it is meant to pin.
    for (uint32_t i = 0; i < 4; i++) {
        const uint32_t line = kLoadBase + 0x2000u + i * 512u;
        b.submit(word_load(line, i, 3u, "chain primary " + std::to_string(i)));
        b.submit(word_load(line, i + 4u, 3u,
                           "chain secondary " + std::to_string(i)));
    }
    b.submit(kTile);
    b.settle("copy and SIMT loads together");

    b.check_copy_reads();
    b.check_completions();
    CC_CHECK(b.loads_checked_ == 24, "every SIMT load must write back once, got "
             << b.loads_checked_);
    CC_CHECK(b.simt_reads_ >= 16,
             "the cold misses must reach the bus, got " << b.simt_reads_);
    // The contention actually happened: the cache staged a read on cycles the
    // engine had work, which is the yield the mux's safety rests on.
    CC_CHECK(b.yield_cycles_ > 0,
             "the cache never claimed the slot while the engine had work — the "
             "scenario did not create the contention it is about");

    const std::vector<uint32_t> words = b.written_words(0, kCopyDstWords);
    b.read_back(words, 2, 9, "the copy image after concurrent SIMT traffic");
    b.settle("the read-back");
    CC_CHECK(b.memory_matches(),
             "external memory diverged from the architectural image");
}

TEST_CASE("CopyCluster: the engine takes the write port from queued SHSTs "
          "without truncating one", "[rtl][copy_mem_smem_cluster]") {
    Bench b(0x2BAD'F00Du);

    // A long descriptor and a stream of SHSTs into a disjoint scratchpad
    // region, submitted together: the engine's grant blocks the SIMT store pop
    // while it holds the port, and every blocked SHST must complete afterwards
    // with its own bytes intact.
    Desc dd = kLinearStraddle;
    dd.r = 8;
    // The SHST stream leaves gaps: a queue pushed with no gap at all can keep
    // the write port busy continuously, and the engine — which reads the busy
    // predicate BEFORE acquiring, precisely so it never truncates a drain —
    // would then be starved rather than contended with.
    b.sm_gap_pct_ = 20;
    b.submit(dd);
    for (uint32_t i = 0; i < 12; i++) {
        b.submit(shst(kShstBaseWord + i * kLanes, i % 8u, 0xA000u + i,
                      "concurrent SHST " + std::to_string(i)));
    }
    b.settle("the descriptor and the SHST stream");

    b.check_copy_reads();
    b.check_completions();
    CC_CHECK(b.grant_over_queue_ > 0,
             "the engine never held the write port with an SHST queued — the "
             "scenario did not create the contention it is about");
    CC_CHECK(b.present_cycles_ > 0, "the engine presented no group at all");

    // Both writers' rows, read back through the one load port.
    const std::vector<uint32_t> copy_words = b.written_words(0, kCopyDstWords);
    const std::vector<uint32_t> shst_words =
        b.written_words(kShstBaseWord, kShstBaseWord + kShstWords);
    CC_CHECK(shst_words.size() == 12u * kLanes,
             "the SHST stream must cover " << (12u * kLanes) << " words, the "
             "reference says " << shst_words.size());
    b.read_back(copy_words, 3, 11, "the copy rows after SHST contention");
    b.read_back(shst_words, 4, 12, "the SHST rows after copy contention");
    b.settle("the read-back");
}

TEST_CASE("CopyCluster: a mixed randomized soak under a storming bus",
          "[rtl][copy_mem_smem_cluster]") {
    const uint32_t seed = sweep_seed(0x5EED'0011u);
    std::cerr << "[copy_mem_smem_cluster] soak seed = " << hex(seed) << "\n";

    // STORM: waitrequest, inter-beat gaps and read-latency jitter, so the
    // transport's hold obligations and the engine's response drain are
    // exercised under a bus that is never uniformly ready.
    Bench b(seed, 25, 20, 4);
    b.gap_pct_ = 20;
    b.sm_gap_pct_ = 25;

    std::mt19937 gen(seed ^ 0x9E37'79B9u);
    auto pick = [&gen](uint32_t lo, uint32_t hi) {
        return lo + static_cast<uint32_t>(gen() % (hi - lo));
    };

    uint32_t shst_word = kShstBaseWord;
    uint32_t load_slot = 0;
    uint32_t store_slot = 0;
    int descs = 0;
    int tiles = 0;
    int linears = 0;

    for (int step = 0; step < 40; step++) {
        switch (gen() % 4u) {
        case 0: {
            // A descriptor, generated inside the documented input contract:
            // word-aligned bases and strides, R >= 1, L >= 4, TILE additionally
            // 256-byte-aligned in D and a multiple of 16 in L, and every row's
            // covering-line count within COPY_MAX_INFLIGHT (the L <= 900 bound).
            Desc dd;
            dd.warp = pick(0, 8);
            dd.mode = gen() % 2u;
            if (dd.mode == 0) {
                dd.l = pick(1, 33) * 16u;              // 16..512, word aligned
                dd.r = pick(1, 6);
                dd.d = pick(0, (kCopyDstWords * 4u - dd.l * dd.r) / 4u) * 4u;
            } else {
                dd.l = pick(1, 9) * 16u;               // 16..128, multiple of 16
                dd.r = pick(1, 6);
                dd.d = pick(0, 8) * 256u;
            }
            dd.g = kCopySrcBase + pick(0, 2048) * 4u;
            dd.s = pick(1, 5) * 128u + pick(0, 8) * 4u;
            if ((dd.g + dd.r * dd.s + dd.l) >= kCopySrcBase + kCopySrcBytes) {
                break;
            }
            bool fits = true;
            uint32_t hi = 0;
            for (uint32_t r = 0; r < dd.r && fits; r++) {
                const uint32_t off = (dd.g + r * dd.s) % kLineBytes;
                if ((off + dd.l + kLineBytes - 1u) / kLineBytes > kSlots) {
                    fits = false;
                }
                for (uint32_t c = 0; c < dd.l; c += 4u) {
                    const uint32_t db = copy_ref::dest_byte(dd, r, c);
                    if (db > hi) hi = db;
                }
            }
            if (!fits || hi >= kCopyDstWords * 4u) break;
            b.submit(dd);
            descs++;
            if (dd.mode == 0) {
                linears++;
            } else {
                tiles++;
            }
            break;
        }
        case 1: {
            const uint32_t warp = pick(0, 8);
            b.submit(word_load(kLoadBase + pick(0, 120) * 128u, warp,
                               1u + (load_slot % 4u),
                               "soak load " + std::to_string(step)));
            load_slot++;
            break;
        }
        case 2: {
            b.submit(word_store(kStoreBase + store_slot * 128u, pick(0, 8),
                                gen(), "soak store " + std::to_string(step)));
            store_slot++;
            break;
        }
        default: {
            if (shst_word + kLanes <= kShstBaseWord + kShstWords) {
                b.submit(shst(shst_word, pick(0, 8), gen(),
                              "soak SHST " + std::to_string(step)));
                shst_word += kLanes;
            }
            break;
        }
        }
        // Let the machine run between submissions so the three faces overlap
        // rather than queueing up behind one another.
        b.run(static_cast<int>(pick(1, 40)));
    }
    b.settle("the soak", 120000);

    b.check_copy_reads();
    b.check_completions();
    CC_CHECK(b.memory_matches(),
             "external memory diverged from the architectural image after the "
             "soak");

    // Coverage floors: a stream that produced no descriptor of one mode, no
    // SIMT traffic or no contention would pass every check above vacuously.
    CC_CHECK(descs >= 3, "the soak generated only " << descs << " descriptors");
    CC_CHECK(linears > 0 && tiles > 0,
             "the soak must generate both modes, got " << linears
             << " LINEAR and " << tiles << " TILE");
    CC_CHECK(b.loads_checked_ > 0 && b.stores_issued_ > 0,
             "the soak produced no SIMT traffic");
    CC_CHECK(b.simt_writes_ == b.stores_issued_,
             "one write burst per SIMT store: " << b.simt_writes_ << " bursts "
             "for " << b.stores_issued_ << " stores");
    CC_CHECK(b.resp_pops_ == b.cp_want_lines_.size(),
             "one response pop per copy line: " << b.resp_pops_ << " pops for "
             << b.cp_want_lines_.size() << " lines");

    // Both scratchpad writers' whole image, read back through the load port.
    const std::vector<uint32_t> copy_words = b.written_words(0, kCopyDstWords);
    const std::vector<uint32_t> shst_words =
        b.written_words(kShstBaseWord, kShstBaseWord + kShstWords);
    b.read_back(copy_words, 5, 13, "the soak's copy image");
    if (!shst_words.empty()) {
        b.read_back(shst_words, 6, 14, "the soak's SHST image");
    }
    b.settle("the soak read-back", 120000);

    // The stream's shape, printed so a seed sweep's evidence is the coverage it
    // reached and not only its exit status.
    std::cerr << "[copy_mem_smem_cluster] soak " << hex(seed)
              << ": cycles=" << b.cycle_
              << " descs=" << descs << " (" << linears << "L/" << tiles << "T)"
              << " copy_lines=" << b.cp_want_lines_.size()
              << " copy_groups=" << b.present_cycles_
              << " simt_loads=" << b.loads_checked_
              << " simt_stores=" << b.stores_issued_
              << " smem_words=" << b.smem_ref_.size()
              << " yield=" << b.yield_cycles_
              << " yield_checks=" << b.yield_checks_
              << " grant_over_queue=" << b.grant_over_queue_ << "\n";
    CC_CHECK(b.present_cycles_ > 0, "the soak presented no scratchpad group");
    // The yield-term drift guard is only worth having if it ran on essentially
    // every cycle: it is a wire-equals-flop equality, so a version of it that
    // sampled a corner would pass against a term that had drifted elsewhere.
    // The allowance covers the cycles either side of reset it deliberately
    // skips.
    CC_CHECK(b.yield_checks_ + 4 >= static_cast<uint64_t>(b.cycle_),
             "the yield-term drift guard ran on " << b.yield_checks_
             << " of " << b.cycle_ << " cycles — it must cover the whole soak");
}

TEST_CASE("CopyCluster: reset mid-traffic returns every face to idle",
          "[rtl][copy_mem_smem_cluster]") {
    Bench b(0x0BAD'0BADu);

    Desc dd = kLinearStraddle;
    dd.r = 8;
    b.submit(dd);
    for (uint32_t i = 0; i < 4; i++) {
        b.submit(word_load(kLoadBase + i * 512u, i, 1u + i,
                           "pre-reset load " + std::to_string(i)));
    }
    for (uint32_t i = 0; i < 4; i++) {
        b.submit(shst(kShstBaseWord + i * kLanes, i, 0xB000u + i,
                      "pre-reset SHST " + std::to_string(i)));
    }
    // Run until the engine is mid-descriptor with the write port held.
    for (int i = 0; i < 4000 && b.present_cycles_ == 0; i++) b.tick();
    CC_CHECK(b.present_cycles_ > 0, "the engine never started writing");

    // §6.6 makes reset a WHOLE-SM event, so the transport's in-flight reads go
    // with it. The bench holds reset until the modelled bus has retired them,
    // which is what that clause means at this boundary.
    b.idle_inputs();
    b.dut.rst_n = 0;
    for (int i = 0; i < 200 && !b.slave.rd_jobs.empty(); i++) {
        b.slave.drive();
        b.dut.eval();
        b.slave.observe();
        b.dut.clk = 1;
        b.dut.eval();
        b.slave.post_edge();
        b.dut.clk = 0;
        b.dut.eval();
    }
    CC_CHECK(b.slave.rd_jobs.empty(), "the modelled bus did not drain");

    // Every bench-side expectation is discarded with the DUT's state: the run
    // before the reset is not resumed. Clearing before the release is what lets
    // the idle cycles below actually be idle.
    b.cp_q_.clear();
    b.cp_want_warps_.clear();
    b.cp_got_warps_.clear();
    b.cp_want_lines_.clear();
    b.cp_got_lines_.clear();
    b.lsu_q_.clear();
    b.await_wb_.clear();
    b.lsu_holding_ = false;
    b.sm_q_.clear();
    b.sm_await_.clear();
    b.smem_ref_.clear();
    b.discard_bus_history();
    b.ref_ = b.phys_;

    b.dut.rst_n = 1;
    b.dut.eval();
    // Two idle cycles: the status outputs are REGISTERED and their reset values
    // are the busy ones (`lsu_l1`'s `st_idle_q` clears to 0), so "idle after
    // reset" is a statement about the first cycles out of reset, not about the
    // reset cycle itself.
    b.run(2);

    CC_CHECK(b.dut.cp_busy_q == 0 && b.dut.cp_fifo_size_q == 0,
             "reset left copy work behind");
    CC_CHECK(b.dut.obs_eng_owned_q == 0 && b.dut.obs_eng_acquire == 0,
             "reset left the write-port grant asserted");
    CC_CHECK(b.dut.obs_copy_rd_req_valid_q == 0 && b.dut.cp_comp_valid_q == 0,
             "reset left an engine output pulse asserted");
    CC_CHECK(b.dut.st_idle != 0, "reset left the LSU holding work");
    CC_CHECK(b.dut.sm_fifo_size_q == 0, "reset left the scratchpad queue full");

    // And the composition runs a fresh descriptor from scratch.
    b.submit(kTile);
    b.settle("the post-reset descriptor");
    b.check_copy_reads();
    b.check_completions();

    const std::vector<uint32_t> words = b.written_words(0, kSmemWords);
    b.read_back(words, 7, 15, "the post-reset descriptor's image");
    b.settle("the post-reset read-back");
}
