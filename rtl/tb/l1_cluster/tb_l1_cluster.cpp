// tb_l1_cluster — SMOKE coverage for rtl/core/l1_cluster.sv, the whole L1 data
// cache as one DUT: the controller (`lsu_l1`) wired to the tag array, the pin
// ledger, the MSHR file, the data array, the fill skid and the external-memory
// transport (spec §5.3, §5.3.1, §5.3.2, §5.3.3, §5.3.4, §5.4, §5.6.1).
//
// WHY THIS TB IS ABOUT DATA AND NOT ABOUT CYCLES. Every leaf below this node
// has its own smoke suite against its own contract, and the controller's
// end-to-end timelines are pinned in `tb/lsu_l1/` against stub siblings. What
// only the composition can state is that the cache RETURNS THE RIGHT BYTES:
// this is the first simulation in which a fetched line actually travels pins ->
// skid -> array -> lanes and a composed store actually travels lanes -> array
// -> tap -> pins. A fill that installs the wrong quarter, a store that composes
// into the wrong row, a drain that replays the wrong metadata and a
// write-around whose byte enables name the wrong bytes are all invisible to a
// cycle count and all visible here.
//
// THE REFERENCE IS TWO FLAT BYTE ARRAYS, and neither is derived from the DUT:
//
//   `phys_`  the physical memory behind the Avalon slave. It starts at a seeded
//            pattern, serves every read the slave returns (through the shared
//            model's `word_source` hook), and is mutated ONLY by write bursts
//            observed at the Avalon face, under their per-beat byte enables.
//   `ref_`   the architectural memory. Same starting image, mutated in PROGRAM
//            ORDER as each store command retires, applying the store's lanes in
//            ascending order.
//   `undef_` which bytes of `ref_` spec §5.2 leaves UNDEFINED: those two or more
//            ACTIVE lanes of one store named with DIFFERING values. §5.2 defines
//            a same-byte collision only when every colliding lane writes the
//            same value, so ascending order is ONE legal outcome and is exact
//            everywhere else. An undefined byte is skipped by the DATA
//            comparisons — the write burst's payload, a load's lane value, and
//            the final `phys_`/`ref_` equality — and by nothing else. Its BYTE
//            ENABLE is still compared exactly, because the enable side of the
//            merge is an OR and the byte IS written; only its value is
//            undefined. The command builders below never produce a
//            differing-value collision except where a scenario asks for one.
//
// A load's expected lane values are snapshotted out of `ref_` when the load
// retires — the cache accepts one command at a time and retires them in order,
// so that snapshot IS the load's program point. Spec §5.4's guarantees are
// exactly what makes `ref_` the right answer regardless of which of §5.3's six
// flows served the load: same-line MSHR merging covers an access behind a fill,
// and the read-ordering screen plus the port's same-address ordering cover a
// load behind a written-around store. At quiescence `phys_` must equal `ref_`
// on every defined byte — a store that never reached the port, or reached it
// with the wrong enables, separates them.
//
// SCOPE. This is the mechanical per-new-module smoke gate of rtl/CLAUDE.md
// § Test-authoring timing, taken while the L1's exploration window is open: one
// pass per §5.3 flow plus a small randomized mixed sweep over an address pool
// sized to force set conflicts. There is deliberately no directed cycle-relation
// suite, no SVA, no mutation arm and no lockstep here — those are authored once
// against the settled shape.
//
// THE CLIENT CONTRACT IS HONORED, NOT PROBED (§5.3.3): the command slot is held
// unchanged while `cmd_stall` is asserted, and a command answered with
// `cmd_done_q && cmd_retry_q` is RE-PRESENTED, because the cache is a
// memoryless consumer and producer-side retry lives in the coalescer.
//
// THE MIXED SWEEP'S SEED IS OVERRIDABLE, AND THAT IS A FEATURE OF THE HARNESS.
// Scenario (h) draws its command stream from one `std::mt19937`, seeded by
// default with the constant the registered CTest gates run at — so `ctest` is
// byte-for-byte reproducible and nothing about it depends on the environment.
// Setting `L1_CLUSTER_SWEEP_SEED` (decimal or `0x`-prefixed) replaces that seed,
// which turns the one shipped stream into a family of them. A single stream is
// one sample of the ordering, arbitration and eviction interleavings this pool
// can produce; an ordering defect that the shipped stream happens to miss shows
// up in a handful of cycles of a different one, so a many-seed sweep is the
// cheapest evidence available at this rung that a §5.3/§5.4 fix generalizes.
// The seed actually used is printed at the head of the scenario.
#include "catch.hpp"

#include "Vl1_cluster.h"
#include "verilated.h"

#include "avalon_slave.h"
#include "l1_phased_walk.h"

#include <array>
#include <cstdint>
#include <cstdlib>
#include <deque>
#include <functional>
#include <iostream>
#include <map>
#include <random>
#include <sstream>
#include <string>
#include <vector>

namespace {

using rtl_tb::AvalonSlave;
using rtl_tb::FixedLatencyMode;
using rtl_tb::kBeats;

// ---------------------------------------------------------------------------
// Geometry, restated from spec §5.3 / lsu_pkg rather than read from the DUT
// ---------------------------------------------------------------------------
constexpr int kLanes = 32;                 // WARP_SIZE
constexpr int kLineBytes = 128;            // spec §5.3, fixed
constexpr int kLineWords = 32;
constexpr int kLines = 256;                // direct-mapped sets
constexpr int kOffW = 7;                   // $clog2(LINE_BYTES)
constexpr int kOffWords = 7;               // ceil(32 * 7 / 32)
// The store payload's beat bus: one eight-lane group per cycle, four of them
// to a warp. Deliberately NOT the transport's `kBeats` — the two are equal at
// the shipped shape and mean different things.
constexpr int kBeatLanes = 8;              // BEAT_LANES
constexpr int kPayBeats = kLanes / kBeatLanes;
constexpr uint32_t kSetMask = kLines - 1;

// The reference memory window: 256 KB = 2,048 lines = 8 aliases per set, which
// is what lets the sweep's pool force conflicts inside one cache-sized region.
constexpr uint32_t kMemBase = 0x0008'0000u;
constexpr uint32_t kMemBytes = 0x0004'0000u;
constexpr uint32_t kBaseLine = kMemBase / kLineBytes;

// The slave's fixed read latency. Long enough that a command issued behind a
// miss is always presented while that miss is still in flight, which is what
// puts the chaining scenarios on the secondary path rather than on the hit path.
constexpr int kReadDelay = 8;

// `cmd_reason_q`, restated from lsu_l1's localparams.
constexpr int kRsnOk = 0;
constexpr int kRsnPinned = 1;
constexpr int kRsnStale = 2;

// One Catch2 assertion per call, with the scenario's own message attached. The
// predicate is collapsed to a bool first so a compound condition is legal here
// (Catch2 refuses to decompose one) and so the message, not the expression, is
// what a failure reads out.
uint64_t g_checks = 0;
#define L1_CHECK(cond, msg)                             \
    do {                                                \
        const bool l1_ok_ = static_cast<bool>(cond);    \
        g_checks++;                                     \
        INFO(msg);                                      \
        REQUIRE(l1_ok_);                                \
    } while (0)

// The mixed sweep's command-stream seed. `dflt` is what the registered gates
// run at; `L1_CLUSTER_SWEEP_SEED` replaces it for a multi-seed sweep. A value
// that does not parse is a hard failure rather than a silent fall-back, because
// a sweep that quietly ran the default seed twenty times would look green.
uint32_t sweep_seed(uint32_t dflt) {
    const char* env = std::getenv("L1_CLUSTER_SWEEP_SEED");
    if (env == nullptr || *env == '\0') return dflt;
    std::string text(env);
    size_t used = 0;
    const unsigned long value = std::stoul(text, &used, 0);
    L1_CHECK(used == text.size() && value <= 0xFFFF'FFFFul,
             "L1_CLUSTER_SWEEP_SEED=\"" << text
             << "\" is not a 32-bit integer");
    return static_cast<uint32_t>(value);
}

uint32_t seed_byte(uint32_t addr) {
    uint32_t x = addr * 0x9E37'79B1u;
    x ^= x >> 15;
    x *= 0x85EB'CA6Bu;
    x ^= x >> 13;
    return x & 0xFFu;
}

uint32_t sext(uint32_t value, int bits) {
    const uint32_t sign = 1u << (bits - 1);
    return (value ^ sign) - sign;
}

// Bytes an access of `size` moves: 0 = byte, 1 = half, 2 = word.
int size_bytes(int size) { return 1 << size; }

std::string hex(uint32_t v) {
    std::ostringstream os;
    os << "0x" << std::hex << v;
    return os.str();
}

// ---------------------------------------------------------------------------
// One client command, in the shape of §5.3.3's registered slot
// ---------------------------------------------------------------------------
struct Cmd {
    bool is_store = false;
    uint32_t line = 0;   // line address (byte address >> 7)
    int size = 2;        // 0 = byte, 1 = half, 2 = word
    bool sgn = false;
    uint32_t mask = 0xFFFF'FFFFu;
    std::array<uint8_t, kLanes> off{};
    std::array<uint32_t, kLanes> data{};
    uint16_t tag = 0;
    std::string what;    // scenario label, for failure messages
};

// What a load's writeback must carry, snapshotted at the load's retirement.
struct ExpectWb {
    uint32_t mask = 0;
    std::array<uint32_t, kLanes> word{};
    std::array<uint8_t, kLanes> off{};
    // Lanes whose access covers a byte §5.2 left undefined: their VALUE is not
    // predictable from `ref_` and goes unchecked. Everything else about the
    // packet — its mask, its tag, every other lane — is checked as usual.
    std::array<bool, kLanes> skip{};
    uint32_t line = 0;
    std::string what;
    uint64_t order = 0;  // retirement sequence number, for chain-order checks
};

// What a store's write-through burst must carry at the Avalon face.
struct ExpectWrite {
    uint32_t line = 0;
    std::array<uint8_t, kLineBytes> data{};
    std::array<bool, kLineBytes> be{};
    // Bytes this store's own lanes disagreed on (§5.2). Their `be` is still
    // required exactly; only `data` goes unchecked.
    std::array<bool, kLineBytes> undef{};
    std::string what;
};

// One completed operation on the Avalon command face.
struct BusOp {
    bool is_read = false;
    uint32_t addr = 0;
    int64_t cycle = 0;   // the cycle its LAST command beat was accepted
};

// ---------------------------------------------------------------------------
// The harness
// ---------------------------------------------------------------------------
class Bench {
public:
    Vl1_cluster dut;
    AvalonSlave<Vl1_cluster> slave;
    std::mt19937 rng;

    std::vector<uint8_t> phys_;   // the memory the slave serves
    std::vector<uint8_t> ref_;    // the architectural memory, in program order
    std::vector<uint8_t> undef_;  // §5.2's undefined bytes of `ref_`

    std::deque<Cmd> queue_;
    Cmd cur_;
    bool in_flight_ = false;

    std::map<uint16_t, ExpectWb> await_wb_;
    std::deque<ExpectWrite> exp_writes_;
    std::vector<BusOp> ops_;

    // The gather buffer file's row, accumulated from the writeback beat face
    // (see sample_wb_beat).
    std::array<uint32_t, kLanes> wb_row_{};

    // Counters the coverage floors read.
    uint64_t retires_ = 0;
    // Bytes this bench's stores left undefined under §5.2. A sweep that is
    // supposed to honor the software contract asserts it stayed zero, so a
    // generator that started producing disagreeing collisions is caught rather
    // than silently masked out of the comparisons.
    uint64_t undef_bytes_ = 0;
    uint64_t retries_ = 0;
    uint64_t retry_pinned_ = 0;
    uint64_t retry_stale_ = 0;
    uint64_t wb_count_ = 0;
    std::vector<std::pair<uint64_t, uint16_t>> wb_order_;  // (arrival, tag)

    int64_t cycle_ = 0;
    uint16_t next_tag_ = 1;

    explicit Bench(uint32_t seed)
        : slave(dut, FixedLatencyMode{kReadDelay}), rng(seed) {
        phys_.resize(kMemBytes);
        for (uint32_t i = 0; i < kMemBytes; i++) {
            phys_[i] = static_cast<uint8_t>(seed_byte(kMemBase + i));
        }
        ref_ = phys_;
        undef_.assign(kMemBytes, 0u);
        slave.word_source = [this](uint32_t addr, int beat, int word) {
            return this->phys_word(addr + static_cast<uint32_t>(beat) * 32u
                                   + static_cast<uint32_t>(word) * 4u);
        };

        idle_inputs();
        // The §5.3.4 copy client is absent from this suite, and an ABSENT
        // second client must be indistinguishable from no second client at all
        // (`copy_engine`'s idle-inertness property): the request face is tied
        // off and the response pop is never asserted, so the cache owns the
        // whole transport exactly as it did before the face existed. The
        // address and id carry values no cache request uses, so a mux that
        // selected the wrong arm would produce traffic this suite's reference
        // cannot match rather than traffic it silently accepts.
        dut.copy_rd_req_valid_q = 0;
        dut.copy_rd_req_addr_q = 0xDEAD'0000u;
        dut.copy_rd_req_id_q = 0xF;
        dut.copy_resp_pop = 0;
        slave.quiesce_inputs();
        dut.rst_n = 0;
        dut.clk = 0;
        dut.eval();
        // Reset holds the faces quiet: nothing may reach the bus, and no
        // response may be published, while `rst_n` is low.
        for (int i = 0; i < 4; i++) {
            L1_CHECK(dut.avl_read == 0 && dut.avl_write == 0,
                     "reset cycle " << i << ": the Avalon command face moved");
            L1_CHECK(dut.cmd_done_q == 0 && dut.wb_valid_q == 0,
                     "reset cycle " << i << ": a client response was published");
            dut.clk = 1;
            dut.eval();
            dut.clk = 0;
            dut.eval();
        }
        dut.rst_n = 1;
        dut.eval();
        cycle_ = 0;
    }

    // ---- memory helpers ----------------------------------------------------
    uint8_t& phys_at(uint32_t addr) {
        return phys_[static_cast<size_t>(addr - kMemBase)];
    }
    uint8_t& ref_at(uint32_t addr) {
        return ref_[static_cast<size_t>(addr - kMemBase)];
    }
    uint8_t& undef_at(uint32_t addr) {
        return undef_[static_cast<size_t>(addr - kMemBase)];
    }
    // Whether an access of `size` at `addr` covers a byte §5.2 left undefined,
    // which makes the whole loaded word unpredictable.
    bool value_undefined(uint32_t addr, int size) {
        for (int b = 0; b < size_bytes(size); b++) {
            if (undef_at(addr + static_cast<uint32_t>(b)) != 0u) return true;
        }
        return false;
    }
    // The two memories, compared everywhere §5.2 defines the byte. An undefined
    // byte holds the ascending-order outcome in `ref_` and whatever the
    // order-free merge produced in `phys_`, and neither is wrong; every other
    // byte, including the other three of an undefined byte's word, is exact.
    bool memory_matches() const {
        for (size_t i = 0; i < ref_.size(); i++) {
            if (undef_[i] != 0u) continue;
            if (phys_[i] != ref_[i]) return false;
        }
        return true;
    }
    uint32_t phys_word(uint32_t addr) {
        uint32_t v = 0;
        for (int b = 0; b < 4; b++) {
            v |= static_cast<uint32_t>(phys_at(addr + static_cast<uint32_t>(b)))
                 << (8 * b);
        }
        return v;
    }
    uint32_t ref_value(uint32_t addr, int size, bool sgn) {
        uint32_t v = 0;
        const int n = size_bytes(size);
        for (int b = 0; b < n; b++) {
            v |= static_cast<uint32_t>(ref_at(addr + static_cast<uint32_t>(b)))
                 << (8 * b);
        }
        return sgn && n < 4 ? sext(v, 8 * n) : v;
    }

    // ---- command queueing --------------------------------------------------
    uint16_t fresh_tag() { return next_tag_++; }

    void push(Cmd c) {
        c.tag = fresh_tag();
        queue_.push_back(c);
    }

    // ---- the clock ---------------------------------------------------------
    void tick() {
        client_pre();
        slave.drive();
        dut.eval();
        // `cmd_dtake` is COMBINATIONAL backward, so the pin it steers resolves
        // in the same cycle: drive it off the settled outputs and re-evaluate.
        drive_wbeat();
        dut.eval();
        observe();
        const bool dtake_now = dut.cmd_dtake != 0;
        dut.clk = 1;
        dut.eval();
        step_walk(dtake_now);
        slave.post_edge();
        dut.clk = 0;
        dut.eval();
        cycle_++;
        drive_wbeat();
    }

    void run(int cycles) {
        for (int i = 0; i < cycles; i++) tick();
    }

    // Everything the TB knows about is finished: no command queued or in
    // flight, no writeback owed, no write burst owed, the cache side idle
    // (§5.6.1's `st_idle_q`) and the bus itself empty.
    bool quiet() const {
        return queue_.empty() && !in_flight_ && await_wb_.empty()
               && exp_writes_.empty() && dut.st_idle_q != 0
               && dut.avl_read == 0 && dut.avl_write == 0
               && slave.rd_jobs.empty();
    }

    void settle(const char* what, int budget = 6000) {
        for (int i = 0; i < budget; i++) {
            if (quiet()) return;
            tick();
        }
        L1_CHECK(false, "timed out after " << budget << " cycles waiting for "
                        << what << ": queued=" << queue_.size()
                        << " in_flight=" << (in_flight_ ? 1 : 0)
                        << " wb_owed=" << await_wb_.size()
                        << " writes_owed=" << exp_writes_.size()
                        << " st_idle_q=" << int(dut.st_idle_q)
                        << " st_stall_q=" << hex(dut.st_stall_q)
                        << " avl_read=" << int(dut.avl_read)
                        << " avl_write=" << int(dut.avl_write));
    }

    // ---- bus accounting ----------------------------------------------------
    int reads() const {
        int n = 0;
        for (const BusOp& o : ops_) {
            if (o.is_read) n++;
        }
        return n;
    }
    int writes() const { return static_cast<int>(ops_.size()) - reads(); }

    int reads_of(uint32_t line) const {
        int n = 0;
        for (const BusOp& o : ops_) {
            if (o.is_read && o.addr == line * kLineBytes) n++;
        }
        return n;
    }
    int writes_of(uint32_t line) const {
        int n = 0;
        for (const BusOp& o : ops_) {
            if (!o.is_read && o.addr == line * kLineBytes) n++;
        }
        return n;
    }

private:
    // The payload beat bus's producer state.
    std::array<uint32_t, kLanes> pay_data_{};
    std::array<uint32_t, kLanes> walk_data_{};
    bool pay_valid_ = false;
    int walk_beat_ = -1;

    // ---- the §5.3.3 client face -------------------------------------------
    // Runs before the cycle's eval, off registered outputs the previous edge
    // published: a resolved attempt is either re-presented (retry) or retired,
    // and the slot is otherwise held untouched while `cmd_stall` is asserted.
    void client_pre() {
        if (dut.cmd_done_q) {
            L1_CHECK(in_flight_,
                     "cycle " << cycle_ << ": cmd_done_q with no attempt in "
                     "flight");
            if (dut.cmd_retry_q) {
                retries_++;
                if (dut.cmd_reason_q == kRsnPinned) retry_pinned_++;
                else if (dut.cmd_reason_q == kRsnStale) retry_stale_++;
                L1_CHECK(dut.cmd_reason_q == kRsnPinned
                             || dut.cmd_reason_q == kRsnStale,
                         "cycle " << cycle_ << ": a retry carried reason "
                         << int(dut.cmd_reason_q) << ", which is not one of "
                         "§5.3's two retry causes (" << cur_.what << ")");
                // Held: the same command is re-presented, unchanged.
            } else {
                L1_CHECK(dut.cmd_reason_q == kRsnOk,
                         "cycle " << cycle_ << ": a retired command carried "
                         "reason " << int(dut.cmd_reason_q) << " ("
                         << cur_.what << ")");
                retire(cur_);
                in_flight_ = false;
            }
        }
        if (!in_flight_ && !queue_.empty()) {
            cur_ = queue_.front();
            queue_.pop_front();
            in_flight_ = true;
        }
        drive_cmd();
    }

    void idle_inputs() {
        dut.cmd_valid_q = 0;
        dut.cmd_is_store_q = 0;
        dut.cmd_line_addr_q = 0;
        dut.cmd_line_addr_lo_q = 0;
        dut.cmd_line_addr_hi_q = 0;
        dut.cmd_line_sel_q = 0;
        dut.cmd_size_q = 0;
        dut.cmd_signed_q = 0;
        dut.cmd_mask_q = 0;
        for (int i = 0; i < kOffWords; i++) dut.cmd_off_q[i] = 0;
        dut.cmd_tag_q = 0;
    }

    // ---- the store payload's beat bus (§5.3.3) ------------------------------
    // The client face carries ONE eight-lane group of store words, not all 32.
    // Beat 0 stands with the presented command — and keeps standing past
    // `cmd_valid_q`, since the producer holds every data field to the outcome —
    // and the cache's `cmd_dtake` pulse starts the walk that puts beat p on the
    // pin during dtake + p. The walk deliberately outlives the attempt, so it
    // is held independently of what is being presented and its data is a COPY
    // taken at the pulse: a walk must not follow a command the producer has
    // since replaced.
    void drive_wbeat() {
        int b = walk_beat_;
        if (dut.cmd_dtake != 0 && b < 0) {
            b = 0;
        }
        for (int i = 0; i < kBeatLanes; i++) {
            uint32_t word = 0xB0A70000u ^ static_cast<uint32_t>(i);
            if (b >= 1) {
                word = walk_data_[static_cast<size_t>(b * kBeatLanes + i)];
            } else if (pay_valid_) {
                word = pay_data_[static_cast<size_t>(i)];
            }
            dut.cmd_wbeat_q[i] = word;
        }
    }

    void step_walk(bool dtake_now) {
        if (dtake_now) {
            L1_CHECK(walk_beat_ < 0,
                     "cycle " << cycle_ << ": cmd_dtake pulsed inside an active "
                     "payload walk — the producer's pointer would re-arm "
                     "mid-stream");
            walk_data_ = pay_data_;
            walk_beat_ = 1;
        } else if (walk_beat_ >= 1) {
            walk_beat_++;
            if (walk_beat_ >= kPayBeats) {
                walk_beat_ = -1;
            }
        }
    }

    static void pack_off(uint32_t* words, int lane, uint8_t off) {
        const int lo = lane * kOffW;
        const int w = lo / 32;
        const int sh = lo % 32;
        const uint32_t v = static_cast<uint32_t>(off) & 0x7Fu;
        words[w] = (words[w] & ~(0x7Fu << sh)) | (v << sh);
        if (sh + kOffW > 32) {
            const int carried = sh + kOffW - 32;
            const uint32_t hm = (1u << carried) - 1u;
            words[w + 1] = (words[w + 1] & ~hm) | ((v >> (32 - sh)) & hm);
        }
    }

    void drive_cmd() {
        if (!in_flight_) {
            idle_inputs();
            return;
        }
        dut.cmd_valid_q = 1;
        dut.cmd_is_store_q = cur_.is_store ? 1 : 0;
        dut.cmd_line_addr_q = cur_.line;
        // The unmuxed pair carries the one line on both slots; seat = slot 0.
        dut.cmd_line_addr_lo_q = cur_.line;
        dut.cmd_line_addr_hi_q = cur_.line;
        dut.cmd_line_sel_q = 0;
        dut.cmd_size_q = static_cast<uint8_t>(cur_.size);
        dut.cmd_signed_q = cur_.sgn ? 1 : 0;
        dut.cmd_mask_q = cur_.mask;
        for (int i = 0; i < kOffWords; i++) dut.cmd_off_q[i] = 0;
        for (int l = 0; l < kLanes; l++) {
            pack_off(&dut.cmd_off_q[0], l, cur_.off[static_cast<size_t>(l)]);
        }
        pay_data_ = cur_.data;
        pay_valid_ = true;
        dut.cmd_tag_q = cur_.tag;
    }

    // A command has been accepted and answered without a retry: apply it to the
    // architectural memory (a store) or snapshot what its writeback must carry
    // (a load). One command is in flight at a time and they retire in order, so
    // this point is the command's program point.
    void retire(const Cmd& c) {
        retires_++;
        const uint32_t base = c.line * kLineBytes;
        if (c.is_store) {
            ExpectWrite ew;
            ew.line = c.line;
            ew.what = c.what;
            // Lanes applied in ASCENDING order, which §5.2 permits and which is
            // exact for every byte no two active lanes disagreed on; each byte
            // they DID disagree on is recorded as undefined and its value is
            // then unchecked here and everywhere downstream.
            std::array<bool, kLineBytes> seen{};
            for (int l = 0; l < kLanes; l++) {
                if (((c.mask >> l) & 1u) == 0) continue;
                const int n = size_bytes(c.size);
                for (int b = 0; b < n; b++) {
                    const uint32_t off = static_cast<uint32_t>(
                        c.off[static_cast<size_t>(l)]) + static_cast<uint32_t>(b);
                    const uint8_t byte = static_cast<uint8_t>(
                        c.data[static_cast<size_t>(l)] >> (8 * b));
                    const size_t k = static_cast<size_t>(off);
                    if (seen[k] && ew.data[k] != byte) ew.undef[k] = true;
                    seen[k] = true;
                    ref_at(base + off) = byte;
                    ew.data[k] = byte;
                    ew.be[k] = true;
                }
            }
            // A store REPLACES the undefined state of every byte it writes: a
            // later store whose lanes agree makes a formerly undefined byte
            // defined again.
            for (int i = 0; i < kLineBytes; i++) {
                const size_t k = static_cast<size_t>(i);
                if (!ew.be[k]) continue;
                if (ew.undef[k]) undef_bytes_++;
                undef_at(base + static_cast<uint32_t>(i)) =
                    ew.undef[k] ? 1u : 0u;
            }
            exp_writes_.push_back(ew);
        } else {
            ExpectWb e;
            e.mask = c.mask;
            e.line = c.line;
            e.what = c.what;
            e.order = retires_;
            e.off = c.off;
            for (int l = 0; l < kLanes; l++) {
                if (((c.mask >> l) & 1u) == 0) continue;
                const uint32_t a = base + c.off[static_cast<size_t>(l)];
                e.word[static_cast<size_t>(l)] = ref_value(a, c.size, c.sgn);
                e.skip[static_cast<size_t>(l)] = value_undefined(a, c.size);
            }
            L1_CHECK(await_wb_.count(c.tag) == 0,
                     "client tag " << c.tag << " reused while outstanding");
            await_wb_.emplace(c.tag, e);
        }
    }

    // ---- mid-cycle observation --------------------------------------------
    void observe() {
        // The extraction's values arrive one BEAT per cycle and the run's last
        // beat shares the completion pulse's cycle, so the row is accumulated
        // first and read by the writeback check on that same cycle — which is
        // the atomicity §5.2.1 promises: nothing looks at a gather buffer's row
        // before the extraction completes.
        sample_wb_beat();
        if (dut.wb_valid_q) check_writeback();
        slave.observe();
        if (!slave.error.empty()) L1_CHECK(false, slave.error);
        drain_bus();
    }

    // The gather buffer file's row, mirrored: a beat overwrites exactly its
    // SERVED slots at its PHASE and leaves the rest alone, so a slot no beat
    // served keeps a previous extraction's value — which `wb_mask_q` tells the
    // consumer to ignore. One row suffices because the cache runs one
    // extraction at a time and the check below only ever reads the lanes of
    // the run that just completed.
    void sample_wb_beat() {
        if (dut.wbb_valid_q == 0) return;
        const int phase = l1walk::apply_wb_beat(
            static_cast<uint32_t>(dut.wbb_ph_oh_q),
            static_cast<uint32_t>(dut.wbb_srv_q), dut.wbb_data_q, kBeatLanes,
            wb_row_);
        L1_CHECK(phase >= 0,
                 "cycle " << cycle_ << ": a writeback beat did not carry "
                          "exactly one phase bit");
    }

    void check_writeback() {
        const uint16_t tag = static_cast<uint16_t>(dut.wb_tag_q);
        auto it = await_wb_.find(tag);
        L1_CHECK(it != await_wb_.end(),
                 "cycle " << cycle_ << ": a writeback arrived carrying client "
                 "tag " << tag << ", which names no outstanding load");
        const ExpectWb& e = it->second;
        L1_CHECK(dut.wb_mask_q == e.mask,
                 "cycle " << cycle_ << ": " << e.what << " (tag " << tag
                 << ") wrote back mask " << hex(dut.wb_mask_q) << ", not the "
                 "command's " << hex(e.mask));

        int bad_lane = -1;
        for (int l = 0; l < kLanes; l++) {
            if (((e.mask >> l) & 1u) == 0) continue;   // §2.6: inactive lanes
            if (e.skip[static_cast<size_t>(l)]) continue;   // §5.2: undefined
            if (wb_row_[static_cast<size_t>(l)] !=
                e.word[static_cast<size_t>(l)]) {
                bad_lane = l;
                break;
            }
        }
        std::ostringstream os;
        if (bad_lane >= 0) {
            const uint32_t addr = e.line * kLineBytes
                                  + e.off[static_cast<size_t>(bad_lane)];
            os << "cycle " << cycle_ << ": " << e.what << " (tag " << tag
               << ", line " << hex(e.line) << ") returned "
               << hex(wb_row_[static_cast<size_t>(bad_lane)])
               << " for lane " << bad_lane
               << " at byte address " << hex(addr) << ", not the reference's "
               << hex(e.word[static_cast<size_t>(bad_lane)]);
        }
        L1_CHECK(bad_lane < 0, os.str());

        wb_order_.emplace_back(e.order, tag);
        wb_count_++;
        await_wb_.erase(it);
    }

    // Every command beat the slave accepted since the last cycle: a read is one
    // op, a write is kBeats beats whose payload is applied to the physical
    // memory under its own byte enables.
    void drain_bus() {
        while (bus_seen_ < slave.accepted.size()) {
            const rtl_tb::AcceptedBeat& beat = slave.accepted[bus_seen_++];
            if (beat.is_read) {
                L1_CHECK(beat.burstcount == static_cast<uint32_t>(kBeats),
                         "cycle " << cycle_ << ": a read burst at "
                         << hex(beat.addr) << " asked for "
                         << beat.burstcount << " beats, not " << kBeats);
                ops_.push_back({true, beat.addr, cycle_});
                continue;
            }
            if (wr_beat_ == 0) {
                wr_addr_ = beat.addr;
                wr_be_.fill(false);
                wr_data_.fill(0);
            }
            L1_CHECK(beat.addr == wr_addr_,
                     "cycle " << cycle_ << ": write beat " << wr_beat_
                     << " of a burst moved from " << hex(wr_addr_) << " to "
                     << hex(beat.addr));
            for (int j = 0; j < 32; j++) {
                if (((beat.byteenable >> j) & 1u) == 0) continue;
                const int idx = wr_beat_ * 32 + j;
                const uint8_t byte = static_cast<uint8_t>(
                    beat.wdata[static_cast<size_t>(j / 4)] >> (8 * (j % 4)));
                wr_be_[static_cast<size_t>(idx)] = true;
                wr_data_[static_cast<size_t>(idx)] = byte;
                phys_at(wr_addr_ + static_cast<uint32_t>(idx)) = byte;
            }
            if (++wr_beat_ == kBeats) {
                wr_beat_ = 0;
                ops_.push_back({false, wr_addr_, cycle_});
                match_write();
            }
        }
    }

    // §5.4: same-line store order is preserved, cross-line store order is not
    // (a chained secondary inserts at its drain), so a completed burst is
    // matched against the OLDEST outstanding expectation for ITS line.
    void match_write() {
        const uint32_t line = wr_addr_ / kLineBytes;
        auto it = exp_writes_.begin();
        for (; it != exp_writes_.end(); ++it) {
            if (it->line == line) break;
        }
        L1_CHECK(it != exp_writes_.end(),
                 "cycle " << cycle_ << ": a write burst reached the port for "
                 "line " << hex(line) << ", which no store command named");
        if (it == exp_writes_.end()) return;

        int bad = -1;
        bool bad_is_be = false;
        for (int i = 0; i < kLineBytes; i++) {
            const size_t k = static_cast<size_t>(i);
            if (wr_be_[k] != it->be[k]) {
                bad = i;
                bad_is_be = true;
                break;
            }
            // §5.2: a byte the store's own lanes disagreed on is undefined, so
            // only its ENABLE (compared just above) is required here.
            if (it->undef[k]) continue;
            if (it->be[k] && wr_data_[k] != it->data[k]) {
                bad = i;
                break;
            }
        }
        std::ostringstream os;
        if (bad >= 0) {
            const size_t k = static_cast<size_t>(bad);
            os << "cycle " << cycle_ << ": " << it->what << "'s write burst at "
               << hex(wr_addr_) << " ";
            if (bad_is_be) {
                os << "enabled byte " << bad << " = " << (wr_be_[k] ? 1 : 0)
                   << " where the store's lanes named " << (it->be[k] ? 1 : 0)
                   << " (§5.3.2: the record carries exactly the bytes the "
                      "lanes named)";
            } else {
                os << "carried " << hex(wr_data_[k]) << " at byte " << bad
                   << ", not the store's " << hex(it->data[k]);
            }
        }
        L1_CHECK(bad < 0, os.str());
        exp_writes_.erase(it);
    }

    size_t bus_seen_ = 0;
    int wr_beat_ = 0;
    uint32_t wr_addr_ = 0;
    std::array<bool, kLineBytes> wr_be_{};
    std::array<uint8_t, kLineBytes> wr_data_{};
};

// ---------------------------------------------------------------------------
// Command builders. Every lane's offset is naturally aligned for the access
// size (the §2.1 contract the array's producer owns), and inactive lanes carry
// legal offsets too so nothing depends on a don't-care.
// ---------------------------------------------------------------------------
uint8_t aligned_off(int lane, int size) {
    const int word = lane;                     // lane l owns word l by default
    const int within = size == 2 ? 0 : (size == 1 ? ((lane & 1) << 1)
                                                  : (lane & 3));
    return static_cast<uint8_t>((word * 4 + within) & (kLineBytes - 1));
}

Cmd load(uint32_t line, int size, bool sgn, uint32_t mask, const char* what,
         int off_rot = 0) {
    Cmd c;
    c.is_store = false;
    c.line = line;
    c.size = size;
    c.sgn = sgn;
    c.mask = mask;
    c.what = what;
    for (int l = 0; l < kLanes; l++) {
        c.off[static_cast<size_t>(l)] =
            aligned_off((l + off_rot) & (kLanes - 1), size);
    }
    return c;
}

Cmd store(uint32_t line, int size, uint32_t mask, uint32_t payload_seed,
          const char* what, int off_rot = 0) {
    Cmd c = load(line, size, false, mask, what, off_rot);
    c.is_store = true;
    for (int l = 0; l < kLanes; l++) {
        c.data[static_cast<size_t>(l)] =
            payload_seed ^ (0x0101'0101u * static_cast<uint32_t>(l + 1));
    }
    return c;
}

// ---------------------------------------------------------------------------
// A QUARTER-CROSSING layout. `aligned_off` above gives lane l word l, so each
// group of eight lanes covers eight consecutive words — one whole 32-byte
// quarter of the line — and the data array's fixed phased walk (spec §5.3)
// runs at its four-beat floor. This layout instead steps the quarter on every
// lane, `word = (l % 4) * 8 + l / 4`, so every group of eight reaches ALL FOUR
// quarters and the walk runs at its sixteen-beat ceiling: a store's bytes
// leave through sixteen compose taps instead of four, and a load's lanes are
// gathered a quarter at a time with each group's eight lanes spread over four
// beats.
//
// All 32 words are distinct, so a store under this layout is byte-disjoint at
// every access size and §5.2 leaves nothing undefined — every byte of the
// burst and of the read-back is compared exactly.
// ---------------------------------------------------------------------------
uint8_t crossing_off(int lane, int size) {
    const int word = (lane % 4) * 8 + lane / 4;
    const int within = size == 2 ? 0 : (size == 1 ? ((lane & 1) << 1)
                                                  : (lane & 3));
    return static_cast<uint8_t>((word * 4 + within) & (kLineBytes - 1));
}

Cmd crossing_load(uint32_t line, int size, bool sgn, uint32_t mask,
                  const char* what) {
    Cmd c;
    c.is_store = false;
    c.line = line;
    c.size = size;
    c.sgn = sgn;
    c.mask = mask;
    c.what = what;
    for (int l = 0; l < kLanes; l++) {
        c.off[static_cast<size_t>(l)] = crossing_off(l, size);
    }
    return c;
}

Cmd crossing_store(uint32_t line, int size, uint32_t mask,
                   uint32_t payload_seed, const char* what) {
    Cmd c = crossing_load(line, size, false, mask, what);
    c.is_store = true;
    for (int l = 0; l < kLanes; l++) {
        c.data[static_cast<size_t>(l)] =
            payload_seed ^ (0x0101'0101u * static_cast<uint32_t>(l + 1));
    }
    return c;
}

// A store whose lanes 16..31 name the SAME bytes as lanes 0..15, and always
// from a DIFFERENT beat, since a beat carries `line_port_beat_lanes` = 8 lanes.
// It is the §5.2 same-byte collision at its widest — 64 of the line's 128 bytes
// contended, across beats — and `agree` picks which half of the rule it states:
//
//   agree   every colliding pair writes the SAME word, so §5.2's carve-out
//           applies and every byte is DEFINED. The resident line, the §5.3.2
//           write-through record and the read-back are all compared exactly, so
//           a merge that dropped one contender, or mixed the two into a byte
//           neither wrote, fails on the value.
//   !agree  the pairs DISAGREE, so those 64 bytes are undefined. Their values go
//           unchecked; their byte ENABLES do not — the enable side is an OR, so
//           every contended byte must still be written, and the 64 bytes NO lane
//           named must still be clear in the burst.
Cmd colliding_store(uint32_t line, uint32_t payload_seed, bool agree,
                    const char* what) {
    Cmd c;
    c.is_store = true;
    c.line = line;
    c.size = 2;
    c.mask = 0xFFFF'FFFFu;
    c.what = what;
    for (int l = 0; l < kLanes; l++) {
        const int slot = l & 15;
        c.off[static_cast<size_t>(l)] =
            static_cast<uint8_t>((slot * 4) & (kLineBytes - 1));
        // Keying the datum on the SLOT rather than the lane is what makes the
        // two contenders for a byte agree.
        const int src = agree ? slot : l;
        c.data[static_cast<size_t>(l)] =
            payload_seed ^ (0x1234'5678u * static_cast<uint32_t>(src + 1));
    }
    return c;
}

}  // namespace

// ===========================================================================
// (a) Reset
// ===========================================================================
TEST_CASE("L1Cluster: reset leaves every face quiet and the cache idle",
          "[rtl][l1_cluster]") {
    Bench b(0xA11'0001u);
    // The Avalon face and the client response channel stayed quiet THROUGH
    // reset (asserted in the constructor). Past it, the cache-side half of
    // §5.6.1's kernel-completion condition must come up idle — `st_idle_q` is
    // registered and resets low, so it needs the pipe's own depth to publish
    // the condition — and must then stay idle while nothing is presented.
    b.run(2);
    for (int i = 0; i < 16; i++) {
        L1_CHECK(b.dut.st_idle_q != 0,
                 "cycle " << b.cycle_ << ": st_idle_q is clear in an idle "
                 "cache");
        L1_CHECK(b.dut.st_stall_q == 0,
                 "cycle " << b.cycle_ << ": st_stall_q = "
                 << hex(b.dut.st_stall_q) << " with nothing presented");
        L1_CHECK(b.dut.cmd_stall == 0,
                 "cycle " << b.cycle_ << ": cmd_stall blocks an idle cache");
        L1_CHECK(b.dut.cmd_done_q == 0 && b.dut.wb_valid_q == 0,
                 "cycle " << b.cycle_ << ": a response was published with no "
                 "command");
        L1_CHECK(b.dut.avl_read == 0 && b.dut.avl_write == 0,
                 "cycle " << b.cycle_ << ": the Avalon face moved with no "
                 "command");
        L1_CHECK(b.dut.mem_rd_slot_staged == 0,
                 "cycle " << b.cycle_ << ": the shared read slot carries a "
                 "claim in an idle cache");
        b.tick();
    }
    L1_CHECK(b.ops_.empty(), "reset produced " << b.ops_.size()
                             << " bus operations");
}

// ===========================================================================
// (b) Cold load miss -> fill -> the load's own data
// ===========================================================================
TEST_CASE("L1Cluster: a cold load miss fetches its line and returns its bytes",
          "[rtl][l1_cluster]") {
    Bench b(0xA11'0002u);
    const uint32_t line = kBaseLine + 3;

    b.push(load(line, 2, false, 0xFFFF'FFFFu, "the cold word load"));
    b.settle("the cold miss to complete");

    L1_CHECK(b.reads() == 1, "the cold miss issued " << b.reads()
                             << " external reads, not one");
    L1_CHECK(b.ops_[0].addr == line * kLineBytes,
             "the fetch went to " << hex(b.ops_[0].addr) << ", not the line's "
             << hex(line * kLineBytes));
    L1_CHECK(b.writes() == 0,
             "a load miss produced " << b.writes() << " write bursts (§5.3: a "
             "read miss allocates and fetches, and writes nothing)");
    L1_CHECK(b.wb_count_ == 1, "the load produced " << b.wb_count_
                               << " writebacks, not one");
}

// Sub-word sizes and sign extension live in the lane<->line crossing (§5.3's
// read hit, "the bytes for each lane ... using per-lane byte offsets"), so a
// fill's delivery has to carry them: the drain replay is an ordinary GATHER of
// the installed row and shapes each lane's bytes itself.
TEST_CASE("L1Cluster: a fill delivers sub-word lanes sized and sign-extended",
          "[rtl][l1_cluster]") {
    Bench b(0xA11'0003u);
    struct Arm {
        int size;
        bool sgn;
        const char* what;
    };
    const Arm arms[] = {
        {0, true,  "the signed byte load"},
        {0, false, "the unsigned byte load"},
        {1, true,  "the signed half load"},
        {1, false, "the unsigned half load"},
    };
    uint32_t line = kBaseLine + 0x40;
    for (const Arm& a : arms) {
        b.push(load(line, a.size, a.sgn, 0xFFFF'FFFFu, a.what));
        b.settle(a.what);
        line += 0x40;
    }
    L1_CHECK(b.wb_count_ == 4, "the four sub-word loads produced "
                               << b.wb_count_ << " writebacks");
    L1_CHECK(b.reads() == 4, "the four cold lines took " << b.reads()
                             << " fetches, not four");
}

// ===========================================================================
// (c) Load hit on the installed line
// ===========================================================================
TEST_CASE("L1Cluster: a load hit on the filled line issues no external read",
          "[rtl][l1_cluster]") {
    Bench b(0xA11'0004u);
    const uint32_t line = kBaseLine + 0x21;

    b.push(load(line, 2, false, 0xFFFF'FFFFu, "the priming miss"));
    b.settle("the priming miss");
    const int after_miss = b.reads();
    L1_CHECK(after_miss == 1, "the priming miss took " << after_miss
                              << " fetches");

    // A DIFFERENT lane->byte mapping and a partial mask, so what is checked is
    // the extraction out of the installed row and not a replay of the first
    // command's answer.
    b.push(load(line, 0, true, 0x0F0F'0F0Fu, "the byte load hit", 5));
    b.push(load(line, 1, false, 0xFFFF'0000u, "the half load hit", 11));
    b.push(load(line, 2, false, 0xFFFF'FFFFu, "the word load hit", 17));
    b.settle("the three hits");

    L1_CHECK(b.reads() == after_miss,
             "a hit on the installed line issued " << (b.reads() - after_miss)
             << " external reads (§5.3: the line is present)");
    L1_CHECK(b.writes() == 0, "the hits produced " << b.writes()
                              << " write bursts");
    L1_CHECK(b.wb_count_ == 4, "four loads produced " << b.wb_count_
                               << " writebacks");
}

// ===========================================================================
// (d) Store hit, then a load hit that reads it back
// ===========================================================================
TEST_CASE("L1Cluster: a store hit lands in the line and writes through",
          "[rtl][l1_cluster]") {
    Bench b(0xA11'0005u);
    const uint32_t line = kBaseLine + 0x55;

    b.push(load(line, 2, false, 0xFFFF'FFFFu, "the priming miss"));
    b.settle("the priming miss");
    const int reads_before = b.reads();

    // Lanes 16..31 collide byte-for-byte with lanes 0..15, in the other beat.
    // AGREEING first: §5.2's carve-out makes every one of those bytes defined,
    // so the resident line, the write-through record and the read-back are all
    // compared exactly and nothing is masked.
    b.push(colliding_store(line, 0xDEAD'0000u, true,
                           "the agreeing colliding store hit"));
    b.settle("the agreeing store hit");

    L1_CHECK(b.writes_of(line) == 1,
             "the store hit produced " << b.writes_of(line)
             << " write bursts for its line, not one (§5.3.2: every store "
             "pushes one entry)");
    L1_CHECK(b.reads() == reads_before,
             "the store hit issued " << (b.reads() - reads_before)
             << " external reads (a hit fetches nothing)");

    // Read it back out of the array — no new fetch, so this is the resident
    // line and not a re-read of memory.
    b.push(load(line, 2, false, 0xFFFF'FFFFu, "the read-back hit"));
    b.push(load(line, 0, true, 0xFFFF'FFFFu, "the sub-word read-back hit", 3));
    b.settle("the read-back");
    L1_CHECK(b.reads() == reads_before,
             "the read-back re-fetched the line " << (b.reads() - reads_before)
             << " times");
    L1_CHECK(b.memory_matches(),
             "the physical memory and the architectural reference diverged "
             "after a store hit's write-through");

    // DISAGREEING, on a line of its own. The 64 contended bytes are undefined
    // and their values go unchecked; everything the rule still pins does not.
    // match_write compares the burst's byte enables to the lanes' named set byte
    // for byte, so a contended byte that stopped being written — and any byte no
    // lane named that started being written — fails there, and the read-back
    // still has to return the 64 bytes NO lane named exactly.
    const uint32_t line2 = kBaseLine + 0x56;
    b.push(load(line2, 2, false, 0xFFFF'FFFFu, "the second priming miss"));
    b.settle("the second priming miss");
    const int reads_before2 = b.reads();
    b.push(colliding_store(line2, 0xBEEF'0000u, false,
                           "the disagreeing colliding store hit"));
    b.push(load(line2, 2, false, 0xFFFF'FFFFu, "the disagreeing read-back"));
    b.settle("the disagreeing store hit");
    L1_CHECK(b.writes_of(line2) == 1,
             "the disagreeing store hit produced " << b.writes_of(line2)
             << " write bursts for its line, not one");
    L1_CHECK(b.reads() == reads_before2,
             "the disagreeing store hit issued " << (b.reads() - reads_before2)
             << " external reads");
    L1_CHECK(b.memory_matches(),
             "the physical memory and the architectural reference diverged on a "
             "DEFINED byte after a disagreeing collision");
}

// ===========================================================================
// (d2) A store and a load whose PHASES SPAN QUARTERS
// ===========================================================================
TEST_CASE("L1Cluster: a store and a load whose phases span all four quarters "
          "move exactly the right bytes",
          "[rtl][l1_cluster]") {
    Bench b(0xA11'000Du);
    const uint32_t line = kBaseLine + 0x63;

    // END-TO-END PROOF THAT THE NARROWED LANE<->LINE DATAPATH ROUTES. Every
    // other command this bench builds keeps a phase inside one quarter, so its
    // stores compose one whole quarter per beat and its loads gather one whole
    // quarter per beat — the shape a quarter-wide port handles without ever
    // having to place a beat's bytes anywhere but where the phase already sat.
    // Here every phase reaches all four quarters, so the store's eight lanes
    // per phase are merged FOUR bytes-in-a-quarter at a time and enabled into
    // four different quarters of the line, and the load's eight lanes per
    // phase are extracted from four different quarter slices into four
    // different subsets of the result rank. A compose whose byte enables were
    // placed by the PHASE rather than by the served quarter, or a gather whose
    // quarter select did not follow the walk, corrupts bytes here and nowhere
    // else in this bench.
    b.push(load(line, 2, false, 0xFFFF'FFFFu, "the priming miss"));
    b.settle("the priming miss");
    const int reads_before = b.reads();

    // The store: 32 distinct words, so the burst's byte enables must name the
    // whole line and its data must be exactly what the lanes carried. Both are
    // compared byte for byte inside match_write().
    b.push(crossing_store(line, 2, 0xFFFF'FFFFu, 0x0C40'0000u,
                          "the quarter-crossing word store"));
    // Read it back BOTH ways: through the same crossing layout, and through
    // the packed layout, so a byte that landed in the wrong quarter is caught
    // whichever way the gather reaches it.
    b.push(crossing_load(line, 2, false, 0xFFFF'FFFFu,
                         "the quarter-crossing read-back"));
    b.push(load(line, 2, false, 0xFFFF'FFFFu, "the packed read-back"));
    b.settle("the quarter-crossing store");

    L1_CHECK(b.writes_of(line) == 1,
             "the quarter-crossing store produced " << b.writes_of(line)
             << " write bursts for its line, not one");
    L1_CHECK(b.reads() == reads_before,
             "the quarter-crossing store or its read-backs fetched the line "
             << (b.reads() - reads_before) << " times");

    // SUB-WORD under the same layout: each served lane names one byte inside
    // the quarter its beat serves, so the enable placement is exercised at
    // byte granularity as well as at quarter granularity, and the 96 bytes no
    // lane names must survive.
    b.push(crossing_store(line, 0, 0xFFFF'FFFFu, 0x0B10'0000u,
                          "the quarter-crossing byte store"));
    b.push(crossing_load(line, 0, true, 0xFFFF'FFFFu,
                         "the signed byte read-back"));
    b.push(load(line, 2, false, 0xFFFF'FFFFu, "the word read-back after it"));
    b.settle("the quarter-crossing byte store");

    // A PARTIAL MASK on the crossing layout: some phases then reach fewer than
    // four quarters and one may reach none at all, so the walk's length varies
    // phase by phase inside a single operation — and the bytes the inactive
    // lanes name must be untouched.
    b.push(crossing_store(line, 2, 0x000F'0F0Fu, 0x0A50'0000u,
                          "the masked quarter-crossing store"));
    b.push(load(line, 2, false, 0xFFFF'FFFFu, "the masked read-back"));
    b.settle("the masked quarter-crossing store");

    L1_CHECK(b.undef_bytes_ == 0u,
             "the quarter-crossing layout produced " << b.undef_bytes_
             << " undefined bytes, so it was not byte-disjoint and its data "
             "comparisons were masked");
    L1_CHECK(b.memory_matches(),
             "the physical memory and the architectural reference diverged "
             "after stores whose phases spanned quarters");
}

// ===========================================================================
// (e) Written-around store miss
// ===========================================================================
TEST_CASE("L1Cluster: a store miss writes around and installs nothing",
          "[rtl][l1_cluster]") {
    Bench b(0xA11'0006u);
    const uint32_t line = kBaseLine + 0x77;

    // Sub-word lanes under a partial mask: the record must carry exactly those
    // bytes and no others (§5.3.2's masked entry).
    b.push(store(line, 1, 0x00FF'FF00u, 0xC0DE'0000u,
                 "the written-around half store"));
    b.settle("the written-around store");

    L1_CHECK(b.reads() == 0,
             "the store miss issued " << b.reads() << " external reads (§5.3: "
             "a store miss allocates nothing and fetches nothing)");
    L1_CHECK(b.writes() == 1,
             "the store miss produced " << b.writes()
             << " write bursts, not one");
    // The burst's per-beat byte enables were compared byte for byte against the
    // lanes' named set inside match_write(); reaching here means they agreed.

    // Nothing was installed, so the line is NOT resident: a load of it must
    // MISS and fetch. That fetch is the proof the array was left alone — and
    // it must return the written-through bytes, which is §5.4's store->load
    // closure at the port.
    b.push(load(line, 2, false, 0xFFFF'FFFFu, "the load behind the write-around"));
    b.settle("the load behind the write-around");

    L1_CHECK(b.reads_of(line) == 1,
             "the load after a written-around store hit in the cache instead "
             "of fetching (" << b.reads_of(line) << " fetches of the line): "
             "§5.3's write-around installs nothing");
    L1_CHECK(b.ops_[0].is_read == false && b.ops_[1].is_read == true,
             "the write burst did not precede the fetch at the port");
    L1_CHECK(b.memory_matches(),
             "the physical memory and the architectural reference diverged "
             "after a written-around store");
}

// ===========================================================================
// (f) Chained store miss: a store onto an in-flight fill
// ===========================================================================
TEST_CASE("L1Cluster: a store onto an in-flight fill chains and lands",
          "[rtl][l1_cluster]") {
    Bench b(0xA11'0007u);
    const uint32_t line = kBaseLine + 0x91;

    // Both queued at once: the load miss retires at its ALLOCATE, so the store
    // is presented while the fill is still in flight (the slave's fixed read
    // latency is far longer than the client cadence). §5.3's store-miss fork
    // must find the same-line MSHR and chain, not write around.
    b.push(load(line, 2, false, 0xFFFF'FFFFu, "the chain primary"));
    b.push(store(line, 2, 0xFFFF'FFFFu, 0xBEEF'0000u,
                 "the chained store secondary"));
    b.settle("the chain");

    L1_CHECK(b.reads_of(line) == 1,
             "the chained store issued its own fetch (" << b.reads_of(line)
             << " reads of the line): §5.3.1's secondary inherits the "
             "primary's");
    L1_CHECK(b.writes_of(line) == 1,
             "the chained store produced " << b.writes_of(line)
             << " write bursts, not one");

    // A secondary drains AFTER the fill installs, so its write-through reaches
    // the port after the fetch it chained onto.
    int64_t read_cycle = -1;
    int64_t write_cycle = -1;
    for (const BusOp& o : b.ops_) {
        if (o.addr != line * kLineBytes) continue;
        if (o.is_read) read_cycle = o.cycle;
        else write_cycle = o.cycle;
    }
    L1_CHECK(read_cycle >= 0 && write_cycle > read_cycle,
             "the chained store's write burst (cycle " << write_cycle
             << ") did not follow the fill it chained onto (cycle "
             << read_cycle << ")");

    // The store merged into the INSTALLED line: a load of it hits and sees the
    // stored bytes. A write-around would have left the installed copy stale.
    b.push(load(line, 2, false, 0xFFFF'FFFFu, "the post-chain read-back"));
    b.settle("the post-chain read-back");
    L1_CHECK(b.reads_of(line) == 1,
             "the post-chain read-back re-fetched the line, so the fill did "
             "not install");
    L1_CHECK(b.memory_matches(),
             "the physical memory and the architectural reference diverged "
             "after a chained store");
}

// ===========================================================================
// (g) Secondary drain order
// ===========================================================================
TEST_CASE("L1Cluster: a chain's secondaries all complete, in chain order",
          "[rtl][l1_cluster]") {
    Bench b(0xA11'0008u);
    const uint32_t line = kBaseLine + 0xB3;

    // Four same-line commands presented inside one fill's flight: the primary
    // load, then a store, a load and a store as secondaries. §5.3.1 orders a
    // chain by ALLOCATION time, which is program order for one client, and
    // §5.4 turns that into the values each one must see: the primary reads
    // pre-store memory, the middle load reads the first store's bytes, and the
    // line ends carrying both stores.
    b.push(load(line, 2, false, 0xFFFF'FFFFu, "the chain primary load"));
    b.push(store(line, 2, 0x0000'FFFFu, 0x1111'0000u, "chain store #1"));
    b.push(load(line, 2, false, 0xFFFF'FFFFu, "the chain secondary load"));
    b.push(store(line, 2, 0xFFFF'0000u, 0x2222'0000u, "chain store #2"));
    b.settle("the four-member chain");

    L1_CHECK(b.reads_of(line) == 1,
             "the chain issued " << b.reads_of(line) << " fetches, not the "
             "primary's one");
    L1_CHECK(b.writes_of(line) == 2,
             "the chain's two stores produced " << b.writes_of(line)
             << " write bursts");
    L1_CHECK(b.wb_count_ == 2, "the chain's two loads produced " << b.wb_count_
                               << " writebacks");

    // Both gathers arrived, and the older one arrived first: a chain drains in
    // allocation order, so its two loads cannot be delivered out of it.
    L1_CHECK(b.wb_order_.size() == 2,
             "expected two writebacks, saw " << b.wb_order_.size());
    if (b.wb_order_.size() == 2) {
        L1_CHECK(b.wb_order_[0].first < b.wb_order_[1].first,
                 "the chain's writebacks arrived out of allocation order");
    }

    // And the line's final content, read back off the array and compared
    // against memory, carries both stores in program order.
    b.push(load(line, 2, false, 0xFFFF'FFFFu, "the post-chain read-back"));
    b.settle("the post-chain read-back");
    L1_CHECK(b.reads_of(line) == 1,
             "the post-chain read-back re-fetched the line");
    L1_CHECK(b.memory_matches(),
             "the physical memory and the architectural reference diverged "
             "after a four-member chain");
}

// ===========================================================================
// (h) A small randomized mixed sweep over a conflict-heavy address pool
// ===========================================================================
TEST_CASE("L1Cluster: a mixed sweep over conflicting sets stays byte-exact",
          "[rtl][l1_cluster]") {
    Bench b(0xA11'0009u);

    // Three aliases of each of two sets. Direct-mapped, so every alias evicts
    // the others, and with four MSHRs the chains, the pins and the LINE_PINNED
    // retries all have to work for this to terminate at all — never mind
    // return the right bytes.
    const uint32_t pool[] = {
        kBaseLine + 0x0010u, kBaseLine + 0x0110u, kBaseLine + 0x0210u,
        kBaseLine + 0x0011u, kBaseLine + 0x0111u, kBaseLine + 0x0211u,
    };
    constexpr int kPoolSize = 6;
    for (int i = 0; i < kPoolSize; i++) {
        for (int j = i + 1; j < kPoolSize; j++) {
            L1_CHECK(pool[i] != pool[j], "the pool repeats a line");
        }
    }
    L1_CHECK((pool[0] & kSetMask) == (pool[1] & kSetMask)
                 && (pool[1] & kSetMask) == (pool[2] & kSetMask),
             "the pool's first three lines do not alias one set");

    const uint32_t seed = sweep_seed(0x5EED'0F1Cu);
    std::cout << "[tb_l1_cluster] mixed sweep seed: " << seed
              << " (override with L1_CLUSTER_SWEEP_SEED)" << std::endl;
    std::mt19937 rng(seed);
    constexpr int kCommands = 90;
    for (int i = 0; i < kCommands; i++) {
        const uint32_t line = pool[rng() % kPoolSize];
        const int size = static_cast<int>(rng() % 3u);
        const bool is_store = (rng() % 100u) < 40u;
        uint32_t mask = rng() | (1u << (rng() % 32u));  // never empty
        const int rot = static_cast<int>(rng() % 32u);
        Cmd c = is_store
                    ? store(line, size, mask, rng(), "a swept store", rot)
                    : load(line, size, (rng() & 1u) != 0, mask, "a swept load",
                           rot);
        b.push(c);
    }

    b.settle("the mixed sweep", 20000);

    L1_CHECK(b.retires_ == static_cast<uint64_t>(kCommands),
             "the sweep retired " << b.retires_ << " of " << kCommands
             << " commands");
    L1_CHECK(b.undef_bytes_ == 0u,
             "the sweep generated " << b.undef_bytes_ << " differing-value "
             "same-byte collisions, so it violated the §5.2 software contract "
             "and masked that many bytes out of its own comparisons");
    L1_CHECK(b.memory_matches(),
             "the physical memory and the architectural reference diverged "
             "over the sweep");

    // Coverage floors: the pool has to have actually produced conflicts, or the
    // sweep proved nothing about eviction, pinning or the retry path.
    L1_CHECK(b.reads() >= 10,
             "the sweep produced only " << b.reads() << " fetches, so the "
             "aliases were not evicting each other");
    L1_CHECK(b.writes() >= 10,
             "the sweep produced only " << b.writes() << " write bursts");
    L1_CHECK(b.retries_ >= 1,
             "the sweep produced no §5.3.3 retries at all, so neither "
             "LINE_PINNED nor TAG_STALE was reached");
}

TEST_CASE("L1Cluster: assertion count", "[rtl][l1_cluster]") {
    std::cout << "[tb_l1_cluster] Catch2 assertions executed: " << g_checks
              << std::endl;
    REQUIRE(g_checks > 0);
}
