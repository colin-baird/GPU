// tb_lsu_cluster — END-TO-END smoke coverage for rtl/core/lsu_cluster.sv, the
// whole load/store unit as one DUT: address generation (spec §5.1), the
// decoupling FIFO (§5.1), the coalescing unit (§5.2), the load gather buffer
// file (§5.2.1) and the entire L1 data cache (§5.3 and below) in one
// simulation, against the shared tb/mem_common/ Avalon slave model.
//
// WHY THIS TB EXISTS, AND WHAT ONLY IT CAN SAY. Every leaf below this node has
// its own smoke suite against its own contract, and each was driven by a stub
// standing in for its neighbours. What no leaf suite can state is that a WARP
// OPERATION PRODUCES THE RIGHT BYTES: this is the first simulation in which a
// per-lane base register actually travels adders -> FIFO beats -> working
// register -> leader election -> a cache line request -> a fetched line ->
// lane extraction -> a gather row -> one 32-lane writeback packet. A lane that
// took the wrong beat's address, a group that claimed the wrong buffer, a
// sub-word extraction that sign-extended the wrong byte and a store byte two
// lanes agreed on that landed as neither are all invisible to a cycle count,
// invisible to every stub, and visible here.
//
// THE REFERENCE IS AN ARCHITECTURAL MACHINE, NOT A MIRROR OF THE DUT. It
// executes each warp operation the way §5.1/§5.2/§5.3 define it, against a flat
// byte array, and it is written from the spec alone:
//
//   `ref_`   the architectural memory. Same starting image as the physical
//            memory; mutated IN PROGRAM ORDER as each operation is queued,
//            applying a store's lanes in ascending order. A load's expected lane
//            values are snapshotted out of `ref_` at the same point.
//   `undef_` which bytes of `ref_` spec §5.2 leaves UNDEFINED: those two or more
//            ACTIVE lanes of one store named with DIFFERING values. §5.2 defines
//            a same-byte collision only when every colliding lane writes the
//            same value, so ascending order is ONE legal outcome and is exact
//            everywhere else. An undefined byte is skipped by the DATA
//            comparisons — the write burst's payload, a load's lane value, the
//            final `phys_`/`ref_` equality — and by nothing else. Its BYTE
//            ENABLE is still required exactly, because the merge's enable side
//            is an OR and the byte IS written; only its value is undefined. The
//            operation builders never produce a differing-value collision except
//            where a scenario asks for one.
//   `phys_`  the physical memory behind the Avalon slave. Same starting image;
//            serves every read the slave returns, and is mutated ONLY by write
//            bursts observed at the Avalon face under their own byte enables.
//
// SNAPSHOTTING AT QUEUE TIME IS THE PROGRAM POINT, and that rests on a
// structural property of this datapath rather than on luck: §5.2's blocking
// per-warp rule gives the coalescer one working register and one residual, so
// it finishes an entry's last line request before pulling the next, and §5.3.3
// gives the cache one command in flight. Every memory operation the cluster
// performs is therefore issued and retired in the order the AGU accepted it,
// which is the order this TB queues them. §5.4's guarantees then make `ref_`
// the right answer regardless of which of §5.3's flows served a load.
//
// THE GROUPING IS MODELLED TOO, longhand from §5.2 (elect the lowest residual
// lane, group every residual lane aliasing its 128-byte line, clear, repeat),
// because two things need it: the expected write burst per store line group,
// and the coverage claims that a coalesced operation really costs one line
// request and a scattered one really costs 32.
//
// THE DISPATCH DRIVER HONORS THE AGU'S INPUT CONTRACT, which is the reason the
// upstream face is provisional: `op_valid_q` is a one-cycle presentation made
// only while the unit is idle, every operand field is held stable for as long
// as `busy_q` is high, and presentations are spaced by at least the walk (the
// scheduler's §5.1 countdown, modelled here, enforced nowhere in logic). On any
// cycle the unit is neither presented to nor busy the driver POISONS every
// `op_*` field, so a unit that latched an operation or read a lane late fails
// on the data rather than passing by accident.
//
// SCOPE. This is the mechanical composed smoke gate of rtl/CLAUDE.md
// § Test-authoring timing, taken while the LSU front end's exploration window
// is open. Directed cycle-relation suites, SVA, mutation arms and the L2/L3
// collateral are authored once the microarchitecture settles; what is pinned
// here is the small set of END-TO-END latencies the realignment table needs,
// as equalities, and everything else is data.
#include "catch.hpp"

#include "Vlsu_cluster.h"
#include "verilated.h"

#include "avalon_slave.h"

#include <array>
#include <cstdint>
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
// Geometry, restated from the spec and lsu_pkg rather than read from the DUT
// ---------------------------------------------------------------------------
constexpr int kLanes = 32;              // WARP_SIZE
constexpr int kLineBytes = 128;         // spec §5.3, fixed
constexpr int kLines = 256;             // direct-mapped sets
constexpr int kWarps = 8;               // lsu_pkg::NUM_WARPS
constexpr int kFifoEntries = 4;         // spec §5.1's decoupling FIFO depth
constexpr int kAgenBeats = 4;           // LANES / AGEN_BEAT_LANES
constexpr int kBaseWords = 32;          // 1024 b / 32
constexpr int kSBeatWords = 16;         // 512 b / 32
constexpr uint32_t kSetMask = kLines - 1;

// The memory window: 1 MB = 8,192 lines = 32 aliases per set, so a sweep over
// a small pool forces conflicts inside one cache-sized region while leaving the
// scattered scenarios room to name 32 distinct lines per operation.
constexpr uint32_t kMemBase = 0x0008'0000u;
constexpr uint32_t kMemBytes = 0x0010'0000u;
constexpr uint32_t kBaseLine = kMemBase / kLineBytes;

// The fixed-mode slave's read latency, used by every directed scenario.
constexpr int kReadDelay = 8;

// ---------------------------------------------------------------------------
// THE PINNED END-TO-END LATENCIES (the timing model pins the same schedules
// in sim/tests/test_memory_path_composed_timing.cpp; the deltas at the Avalon
// face are the fixed-backend transport divergences the verdict register
// accepts).
//
// Each is measured from the cycle the AGU ACCEPTED an operation (which, out of
// quiescence, is the cycle it was presented) to the cycle the named event is
// first observable at this node's own ports. They are asserted as EQUALITIES:
// a datapath that got faster or slower is a divergence to register, not a
// silent improvement. The internal +3 of the gather file's pick and RAM read
// (§5.2.1's registered divergence 1) is pinned in tb/lsu_gather_file/ where it
// is observable in isolation; here it is one term of these end-to-end numbers.
//
// All four are taken on a fully coalesced operation (one line request) with the
// FIXED-latency slave, so nothing in them is arbitration- or jitter-dependent.
//
// The front end's own share is the same THIRTEEN cycles in all four — the
// coalescer header's pull-to-first-request count made concrete:
//
//     5   the walk — four beats one cycle apart, plus the AGU's select->add
//         rank, the last beat's push sharing its cycle with the meta push
//     1   the addr FIFO's show-ahead
//     1   the coalescer's IDLE -> UNLOAD decision
//     4   its four unload beats, the last carrying the meta pop
//     2   the election: ELECT registers the leader's line, MATCH the group mask
//    ---
//    13   accept -> the first line request standing at the cache's client face
//
// Everything past that is the cache's, already pinned in tb/lsu_l1/ and
// tb/l1_cluster/, plus the gather file's +3 for the miss and hit numbers.
//
// THE CACHE'S SHARE IS AT THE DATA ARRAY'S FLOOR. `l1_data_array` charges the
// §5.3 phased walk's N = SUM_p max(1, quarters phase p touches), so the numbers
// below are only fixed for an access whose every phase stays inside one
// 32-byte quarter. The four timed scenarios therefore use `addr_coalesced`
// with rot = 0 — lane l owning word l, eight consecutive words per phase, one
// whole quarter — which puts N at BEATS. Every OTHER scenario in this file is
// a data-correctness check with no cycle equality, which is what lets them
// rotate and scatter freely (a rot that is not a multiple of eight straddles
// two quarters per phase and doubles the array's occupancy); none of them may
// grow a pinned latency without stating its own N first.
// ---------------------------------------------------------------------------
constexpr int64_t kAcceptToFirstFetch = 21;   // cold load miss -> avl_read
constexpr int64_t kAcceptToWbHit = 28;        // load hit -> wbr_valid_q
constexpr int64_t kAcceptToWbMiss = 56;       // cold load miss -> wbr_valid_q
constexpr int64_t kAcceptToStoreBurst = 28;   // store -> avl_write

// One Catch2 assertion per call, with the scenario's own message attached. The
// predicate is collapsed to a bool first so a compound condition is legal here
// (Catch2 refuses to decompose one) and so the message, not the expression, is
// what a failure reads out.
uint64_t g_checks = 0;
#define LSU_CHECK(cond, msg)                            \
    do {                                                \
        const bool lsu_ok_ = static_cast<bool>(cond);   \
        g_checks++;                                     \
        INFO(msg);                                      \
        REQUIRE(lsu_ok_);                               \
    } while (0)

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

std::string hex(uint64_t v) {
    std::ostringstream os;
    os << "0x" << std::hex << v;
    return os.str();
}

// ---------------------------------------------------------------------------
// One warp operation, in the shape of the provisional dispatch face
// ---------------------------------------------------------------------------
struct Op {
    bool is_store = false;
    bool is_shared = false;
    uint32_t warp = 0;
    uint32_t dest = 1;
    int size = 2;           // 0 = byte, 1 = half, 2 = word
    bool sgn = false;
    uint32_t mask = 0xFFFF'FFFFu;
    uint32_t imm = 0;
    std::array<uint32_t, kLanes> base{};
    std::array<uint32_t, kLanes> stdata{};
    std::string what;
    uint64_t seq = 0;

    uint32_t eaddr(int lane) const {
        return base[static_cast<size_t>(lane)] + imm;
    }
};

// One leader-elected line request, §5.2 longhand.
struct Group {
    uint32_t line = 0;
    uint32_t mask = 0;
};

// What a load's writeback packet must carry, snapshotted at the load's program
// point. Queued per warp: one gather buffer per warp serializes that warp's
// loads (§5.2.1), while the round-robin release reorders across warps.
struct ExpectWb {
    uint32_t warp = 0;
    uint32_t dest = 0;
    uint32_t mask = 0;
    std::array<uint32_t, kLanes> word{};
    std::array<uint32_t, kLanes> addr{};
    // Lanes whose access covers a byte §5.2 left undefined: their VALUE is not
    // predictable from `ref_` and goes unchecked. The packet's warp, dest, mask
    // and every other lane are checked as usual.
    std::array<bool, kLanes> skip{};
    std::string what;
};

// What one store line group's write-through burst must carry at the Avalon
// face (§5.3.2's masked record).
struct ExpectWrite {
    uint32_t line = 0;
    std::array<uint8_t, kLineBytes> data{};
    std::array<bool, kLineBytes> be{};
    // Bytes this group's own lanes disagreed on (§5.2). Their `be` is still
    // required exactly; only `data` goes unchecked.
    std::array<bool, kLineBytes> undef{};
    std::string what;
};

// One completed operation on the Avalon command face.
struct BusOp {
    bool is_read = false;
    uint32_t addr = 0;
    int64_t cycle = 0;
};

// §5.2's leader election, longhand: the lowest residual lane leads, every
// residual lane aliasing its 128-byte line joins, repeat until the residual is
// empty. A fully inactive operation yields no groups at all — which is exactly
// why it must produce no line request and no gather claim.
std::vector<Group> group_op(const Op& op) {
    std::vector<Group> gs;
    uint32_t residual = op.mask;
    while (residual != 0u) {
        int leader = 0;
        while (((residual >> leader) & 1u) == 0u) leader++;
        const uint32_t line = op.eaddr(leader) / kLineBytes;
        Group g;
        g.line = line;
        for (int l = 0; l < kLanes; l++) {
            if (((residual >> l) & 1u) == 0u) continue;
            if (op.eaddr(l) / kLineBytes != line) continue;
            g.mask |= 1u << l;
        }
        gs.push_back(g);
        residual &= ~g.mask;
    }
    return gs;
}

// ---------------------------------------------------------------------------
// The harness
// ---------------------------------------------------------------------------
class Bench {
public:
    Vlsu_cluster dut;
    AvalonSlave<Vlsu_cluster> slave;
    std::mt19937 rng;

    std::vector<uint8_t> phys_;
    std::vector<uint8_t> ref_;
    std::vector<uint8_t> undef_;   // §5.2's undefined bytes of `ref_`

    std::deque<Op> queue_;
    std::array<std::deque<ExpectWb>, kWarps> await_wb_{};
    std::deque<ExpectWrite> exp_writes_;
    std::vector<BusOp> ops_;

    // Counters the coverage floors read.
    uint64_t accepts_ = 0;
    uint64_t wb_count_ = 0;
    // Bytes this bench's stores left undefined under §5.2. A sweep that is
    // supposed to honor the software contract asserts it stayed zero, so a
    // generator that started producing disagreeing collisions is caught rather
    // than silently masked out of the comparisons.
    uint64_t undef_bytes_ = 0;
    uint64_t s_beat_pushes_ = 0;
    uint64_t s_meta_pushes_ = 0;
    uint64_t busy_cycles_ = 0;
    uint64_t defer_cycles_ = 0;   // busy while the FIFO is full: the entry gate
    int max_fifo_ = 0;
    int max_busy_run_ = 0;
    int cur_busy_run_ = 0;
    uint64_t fifo_held_cycles_ = 0;
    uint64_t wbr_hold_cycles_ = 0;
    std::array<uint64_t, kWarps> wb_by_warp_{};
    // Writebacks that retired ahead of an older load of the same warp — legal
    // across a warp's gather entries (§5.2.1), impossible within one.
    uint64_t wb_out_of_order_ = 0;

    // First-event trackers, armed per measurement.
    int64_t ev_first_read_ = -1;
    int64_t ev_first_write_ = -1;
    int64_t ev_first_wbr_ = -1;
    int64_t last_accept_ = -1;

    int64_t cycle_ = 0;
    uint64_t next_seq_ = 1;
    int wb_accept_delay_ = 0;     // extra cycles a writeback request is held
    int gap_pct_ = 0;             // chance of an idle cycle between operations

    std::string fault_;           // first out-of-window access, empty while clean

    // FIXED-latency slave: every directed scenario, and every timing pin.
    explicit Bench(uint32_t seed)
        : slave(dut, FixedLatencyMode{kReadDelay}), rng(seed) {
        init();
    }
    // STORM slave: waitrequest, inter-beat gaps and latency jitter.
    Bench(uint32_t seed, int wait_pct, int gap_pct, int lat)
        : slave(dut, seed ^ 0x5A5Au, wait_pct, gap_pct, lat), rng(seed) {
        init();
    }

    // ---- memory helpers ----------------------------------------------------
    bool in_window(uint32_t addr) const {
        return addr >= kMemBase && addr < kMemBase + kMemBytes;
    }
    void note_fault(uint32_t addr, const char* what) {
        if (fault_.empty()) {
            std::ostringstream os;
            os << what << " reached byte address " << hex(addr)
               << ", outside the reference window ["
               << hex(kMemBase) << ", " << hex(kMemBase + kMemBytes) << ")";
            fault_ = os.str();
        }
    }
    uint8_t phys_read(uint32_t addr) {
        if (!in_window(addr)) {
            note_fault(addr, "an external read");
            return 0;
        }
        return phys_[static_cast<size_t>(addr - kMemBase)];
    }
    void phys_write(uint32_t addr, uint8_t v) {
        if (!in_window(addr)) {
            note_fault(addr, "an external write");
            return;
        }
        phys_[static_cast<size_t>(addr - kMemBase)] = v;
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
    uint32_t phys_word(uint32_t addr) {
        uint32_t v = 0;
        for (int b = 0; b < 4; b++) {
            v |= static_cast<uint32_t>(phys_read(addr + static_cast<uint32_t>(b)))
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

    // ---- the reference model ----------------------------------------------
    // Executes the operation architecturally at its PROGRAM POINT and queues it
    // for the driver. A shared-memory operation leaves the global path entirely
    // (§2.4) and touches neither memory nor the cache.
    // §8's WAW gate, honored on the ISSUE side. A warp may not have two
    // in-flight writes to one register, and at ENTRIES gather buffers per warp
    // (§5.2.1) that is no longer enforced for free by a one-load-at-a-time
    // structure: it is what makes a writeback packet attributable to a load at
    // all, since a warp's entries may retire out of order. Rather than reject
    // a scenario that names one destination twice, the bench does what the
    // scoreboard would have made the program do — give the second load a
    // different register — leaving every scenario's shapes and every
    // diagnostic's label untouched. `x0` is exempt: it is dropped and never
    // reaches the writeback face at all (§5.2.1).
    uint32_t legal_dest(uint32_t warp, uint32_t dest) const {
        bool taken = false;
        for (const ExpectWb& e : await_wb_[warp]) {
            if (e.dest == dest) taken = true;
        }
        if (!taken) return dest;
        for (uint32_t d = 1; d < 32; d++) {
            bool used = false;
            for (const ExpectWb& e : await_wb_[warp]) {
                if (e.dest == d) used = true;
            }
            if (!used) return d;
        }
        return dest;   // unreachable: 31 registers, at most ENTRIES in flight
    }

    void push(Op op) {
        op.seq = next_seq_++;
        if (!op.is_store && !op.is_shared && op.dest != 0u && op.mask != 0u) {
            op.dest = legal_dest(op.warp, op.dest);
        }
        if (!op.is_shared) {
            // The producer's own obligations, checked on the TB side rather
            // than assumed: §2.1's natural alignment and — a property of this
            // harness, not of the spec — that every ACTIVE lane addresses the
            // reference window. Inactive lanes are deliberately free to carry
            // anything, and several scenarios give them out-of-window junk.
            for (int l = 0; l < kLanes; l++) {
                if (((op.mask >> l) & 1u) == 0u) continue;
                const uint32_t a = op.eaddr(l);
                LSU_CHECK((a & static_cast<uint32_t>(size_bytes(op.size) - 1)) == 0u,
                          op.what << ": lane " << l << "'s address " << hex(a)
                          << " is not naturally aligned for size " << op.size);
                LSU_CHECK(in_window(a) && in_window(a + static_cast<uint32_t>(
                                              size_bytes(op.size) - 1)),
                          op.what << ": lane " << l << "'s address " << hex(a)
                          << " is outside the reference window");
            }
            const std::vector<Group> gs = group_op(op);
            if (op.is_store) {
                for (const Group& g : gs) {
                    ExpectWrite ew;
                    ew.line = g.line;
                    ew.what = op.what;
                    // Lanes applied in ASCENDING order — §5.2 permits it, and it
                    // is exact for every byte no two active lanes disagreed on.
                    // Lanes naming DIFFERENT bytes are not a collision and all
                    // land; each byte two lanes named with differing values is
                    // recorded as undefined and its value then goes unchecked
                    // here and everywhere downstream.
                    std::array<bool, kLineBytes> seen{};
                    for (int l = 0; l < kLanes; l++) {
                        if (((g.mask >> l) & 1u) == 0u) continue;
                        const uint32_t a = op.eaddr(l);
                        const int n = size_bytes(op.size);
                        for (int b = 0; b < n; b++) {
                            const uint32_t byte_addr = a + static_cast<uint32_t>(b);
                            const uint8_t byte = static_cast<uint8_t>(
                                op.stdata[static_cast<size_t>(l)] >> (8 * b));
                            const size_t k = static_cast<size_t>(
                                byte_addr - g.line * kLineBytes);
                            if (seen[k] && ew.data[k] != byte) ew.undef[k] = true;
                            seen[k] = true;
                            ref_at(byte_addr) = byte;
                            ew.data[k] = byte;
                            ew.be[k] = true;
                        }
                    }
                    // A store REPLACES the undefined state of every byte it
                    // writes: a later store whose lanes agree makes a formerly
                    // undefined byte defined again.
                    for (int i = 0; i < kLineBytes; i++) {
                        const size_t k = static_cast<size_t>(i);
                        if (!ew.be[k]) continue;
                        if (ew.undef[k]) undef_bytes_++;
                        undef_at(g.line * kLineBytes + static_cast<uint32_t>(i)) =
                            ew.undef[k] ? 1u : 0u;
                    }
                    exp_writes_.push_back(ew);
                }
            } else if (op.mask != 0u && op.dest != 0u) {
                // §5.2.1: a load with no active lane claims nothing and
                // completes at the unload, and an `x0` destination is dropped
                // the cycle its buffer completes. Neither reaches this face.
                ExpectWb e;
                e.warp = op.warp;
                e.dest = op.dest;
                e.mask = op.mask;
                e.what = op.what;
                for (int l = 0; l < kLanes; l++) {
                    if (((op.mask >> l) & 1u) == 0u) continue;
                    e.addr[static_cast<size_t>(l)] = op.eaddr(l);
                    e.word[static_cast<size_t>(l)] =
                        ref_value(op.eaddr(l), op.size, op.sgn);
                    e.skip[static_cast<size_t>(l)] =
                        value_undefined(op.eaddr(l), op.size);
                }
                await_wb_[op.warp].push_back(e);
            }
        }
        queue_.push_back(op);
    }

    // How many line requests the queued operations will cost — the coverage
    // claim a coalesced or scattered scenario rests on.
    static int line_requests(const Op& op) {
        return op.is_shared ? 0 : static_cast<int>(group_op(op).size());
    }

    // ---- the clock ---------------------------------------------------------
    void tick() {
        drive_dispatch();
        drive_wbr_accept();
        slave.drive();
        dut.eval();
        observe();
        dut.clk = 1;
        dut.eval();
        slave.post_edge();
        dut.clk = 0;
        dut.eval();
        cycle_++;
    }

    void run(int cycles) {
        for (int i = 0; i < cycles; i++) tick();
    }

    // Everything the TB knows about is finished: nothing queued or held at the
    // dispatch face, no writeback owed, no write burst owed, the whole cluster
    // idle and the bus empty.
    bool quiet() const {
        for (const std::deque<ExpectWb>& q : await_wb_) {
            if (!q.empty()) return false;
        }
        return queue_.empty() && !holding_ && exp_writes_.empty()
               && dut.st_idle != 0 && dut.avl_read == 0 && dut.avl_write == 0
               && slave.rd_jobs.empty();
    }

    void settle(const char* what, int budget = 20000) {
        for (int i = 0; i < budget; i++) {
            if (quiet()) {
                check_clean();
                return;
            }
            tick();
        }
        size_t owed = 0;
        for (const std::deque<ExpectWb>& q : await_wb_) owed += q.size();
        LSU_CHECK(false, "timed out after " << budget << " cycles waiting for "
                         << what << ": queued=" << queue_.size()
                         << " holding=" << (holding_ ? 1 : 0)
                         << " wb_owed=" << owed
                         << " writes_owed=" << exp_writes_.size()
                         << " st_idle=" << int(dut.st_idle)
                         << " fifo=" << int(dut.st_fifo_count_q)
                         << " l1_stall=" << hex(dut.st_l1_stall_q)
                         << " avl_read=" << int(dut.avl_read)
                         << " avl_write=" << int(dut.avl_write));
    }

    void check_clean() {
        LSU_CHECK(fault_.empty(), fault_);
        LSU_CHECK(slave.error.empty(), slave.error);
    }

    // Run to quiescence and require the two memories to agree — the statement
    // that every store reached the port carrying exactly the bytes its lanes
    // named, and nothing else did. Bytes §5.2 leaves undefined are the one
    // exception: `ref_` holds the ascending-order outcome and `phys_` holds
    // whatever the hardware's order-free merge produced, and neither is wrong.
    // Every other byte, including the other three of an undefined byte's word,
    // is exact.
    void settle_and_compare(const char* what, int budget = 20000) {
        settle(what, budget);
        int bad = -1;
        for (size_t i = 0; i < ref_.size(); i++) {
            if (undef_[i] != 0u) continue;
            if (phys_[i] != ref_[i]) {
                bad = static_cast<int>(i);
                break;
            }
        }
        LSU_CHECK(bad < 0,
                  "the physical memory and the architectural reference diverged "
                  "after " << what << " at byte address "
                  << hex(kMemBase + static_cast<uint32_t>(bad < 0 ? 0 : bad)));
    }

    // ---- measurement -------------------------------------------------------
    void arm_events() {
        ev_first_read_ = -1;
        ev_first_write_ = -1;
        ev_first_wbr_ = -1;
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

    bool holding_ = false;

private:
    void init() {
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

        poison_op();
        dut.s_entry_free_q = 1;
        dut.wbr_accept = 0;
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
        // Reset holds every face quiet: nothing may reach the bus, no writeback
        // may be requested, and the AGU may not claim to be working.
        for (int i = 0; i < 4; i++) {
            LSU_CHECK(dut.avl_read == 0 && dut.avl_write == 0,
                      "reset cycle " << i << ": the Avalon command face moved");
            LSU_CHECK(dut.wbr_valid_q == 0,
                      "reset cycle " << i << ": a writeback was requested");
            LSU_CHECK(dut.busy_q == 0,
                      "reset cycle " << i << ": the AGU reported busy");
            LSU_CHECK(dut.s_beat_push_q == 0 && dut.s_meta_push_q == 0,
                      "reset cycle " << i << ": the shared push face moved");
            dut.clk = 1;
            dut.eval();
            dut.clk = 0;
            dut.eval();
        }
        dut.rst_n = 1;
        dut.eval();
        cycle_ = 0;
    }

    // ---- the dispatch face -------------------------------------------------
    // Every `op_*` field driven to a value no scenario uses, so a unit that
    // read one outside its contracted window produces a record that cannot
    // match. Legal on any cycle the AGU is neither presented to nor busy: it
    // holds no operation then, and `op_valid_q` is low.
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
        for (int i = 0; i < kBaseWords; i++) {
            dut.op_base_q[i] = 0xDEAD'0000u + static_cast<uint32_t>(i);
            dut.op_stdata_q[i] = 0xBEEF'0000u + static_cast<uint32_t>(i);
        }
    }

    void drive_fields(const Op& op) {
        dut.op_warp_q = static_cast<uint8_t>(op.warp);
        dut.op_dest_q = static_cast<uint8_t>(op.dest);
        dut.op_is_store_q = op.is_store ? 1 : 0;
        dut.op_is_shared_q = op.is_shared ? 1 : 0;
        dut.op_size_q = static_cast<uint8_t>(op.size);
        dut.op_signed_q = op.sgn ? 1 : 0;
        dut.op_mask_q = op.mask;
        dut.op_imm_q = op.imm;
        for (int l = 0; l < kLanes; l++) {
            dut.op_base_q[l] = op.base[static_cast<size_t>(l)];
            dut.op_stdata_q[l] = op.stdata[static_cast<size_t>(l)];
        }
    }

    // Pre-eval, off the registered `busy_q` the previous edge published. An
    // operation is presented for exactly one cycle and its fields are then held
    // until `busy_q` falls — which covers both the walk and, when the FIFO is
    // full, the AGU's deferral in WAIT.
    void drive_dispatch() {
        if (holding_) {
            dut.op_valid_q = 0;
            if (cycle_ > present_cycle_ && dut.busy_q == 0) {
                holding_ = false;
            } else {
                if (cycle_ == present_cycle_ + 1) {
                    LSU_CHECK(dut.busy_q != 0,
                              "cycle " << cycle_ << ": busy_q did not rise the "
                              "cycle after a presentation (" << cur_.what << ")");
                }
                return;
            }
        }
        if (queue_.empty()) {
            poison_op();
            return;
        }
        if (gap_pct_ > 0 && static_cast<int>(rng() % 100u) < gap_pct_) {
            poison_op();
            return;
        }
        cur_ = queue_.front();
        queue_.pop_front();
        drive_fields(cur_);
        dut.op_valid_q = 1;
        present_cycle_ = cycle_;
        last_accept_ = cycle_;
        holding_ = true;
        accepts_++;
    }

    // COMBINATIONAL backward, and ILLEGAL while `!wbr_valid_q`. The arbiter
    // stand-in holds a request for a configurable number of cycles first, so
    // the round-robin release and the value RAM's output-register hold are
    // exercised rather than assumed.
    void drive_wbr_accept() {
        dut.wbr_accept = 0;
        if (dut.wbr_valid_q == 0) {
            wbr_wait_ = -1;
            return;
        }
        if (wbr_wait_ < 0) {
            wbr_wait_ = wb_accept_delay_ > 0
                            ? static_cast<int>(rng() % static_cast<uint32_t>(
                                  wb_accept_delay_ + 1))
                            : 0;
        }
        if (wbr_wait_ > 0) {
            wbr_wait_--;
            wbr_hold_cycles_++;
            return;
        }
        dut.wbr_accept = 1;
    }

    // ---- mid-cycle observation --------------------------------------------
    void observe() {
        if (dut.busy_q) {
            busy_cycles_++;
            cur_busy_run_++;
            if (dut.st_fifo_count_q == kFifoEntries) defer_cycles_++;
            if (cur_busy_run_ > max_busy_run_) max_busy_run_ = cur_busy_run_;
        } else {
            cur_busy_run_ = 0;
        }
        if (dut.st_fifo_count_q > max_fifo_) {
            max_fifo_ = static_cast<int>(dut.st_fifo_count_q);
        }
        if (dut.st_fifo_count_q != 0) fifo_held_cycles_++;

        if (dut.s_beat_push_q) s_beat_pushes_++;
        if (dut.s_meta_push_q) s_meta_pushes_++;

        if (dut.wbr_valid_q) {
            if (ev_first_wbr_ < 0) ev_first_wbr_ = cycle_;
            check_writeback();
        }
        if (dut.avl_read && ev_first_read_ < 0) ev_first_read_ = cycle_;
        if (dut.avl_write && ev_first_write_ < 0) ev_first_write_ = cycle_;

        slave.observe();
        if (!slave.error.empty()) LSU_CHECK(false, slave.error);
        drain_bus();
    }

    // A writeback request is checked on EVERY cycle it stands — the packet must
    // hold unchanged for the whole request, which is what the gather file's use
    // of the value RAM's output register as the data face depends on — and is
    // consumed on the cycle the stand-in arbiter accepts it.
    //
    // WHICH OUTSTANDING LOAD A PACKET BELONGS TO IS ITS DESTINATION REGISTER,
    // not its position in the warp's queue. §5.2.1 gives a warp several gather
    // entries and retains ordering only WITHIN one: a warp's second load may
    // retire before its first if the first missed and the second hit, and the
    // round-robin pick runs over the flat (warp, entry) space. What makes the
    // destination a sound key is the architectural precondition the geometry
    // rests on — §8's WAW gate forbids two in-flight writes to one register, so
    // a warp's concurrently-outstanding loads name distinct `rd`. This bench
    // owns that obligation on its issue side (see the soak's destination
    // walk), and `expect_for` FAILS rather than guesses if it is ever violated.
    std::deque<ExpectWb>::iterator expect_for(uint32_t warp, uint32_t dest) {
        std::deque<ExpectWb>& q = await_wb_[warp];
        std::deque<ExpectWb>::iterator hit = q.end();
        for (std::deque<ExpectWb>::iterator it = q.begin(); it != q.end(); ++it) {
            if (it->dest != dest) continue;
            if (hit != q.end()) {
                LSU_CHECK(false,
                          "cycle " << cycle_ << ": warp " << warp << " has two "
                          "outstanding loads to x" << dest << ", which §8's WAW "
                          "gate forbids — the bench issued an illegal pair and "
                          "no writeback can be attributed");
                return q.end();
            }
            hit = it;
        }
        return hit;
    }

    void check_writeback() {
        const uint32_t warp = dut.wbr_warp_q;
        LSU_CHECK(warp < kWarps,
                  "cycle " << cycle_ << ": a writeback named warp " << warp);
        if (warp >= kWarps) return;
        LSU_CHECK(!await_wb_[warp].empty(),
                  "cycle " << cycle_ << ": warp " << warp << " requested a "
                  "writeback with no load outstanding for it");
        if (await_wb_[warp].empty()) return;

        std::deque<ExpectWb>::iterator slot =
            expect_for(warp, dut.wbr_dest_q);
        LSU_CHECK(slot != await_wb_[warp].end(),
                  "cycle " << cycle_ << ": warp " << warp << " wrote back to x"
                  << int(dut.wbr_dest_q) << ", which names none of its "
                  << await_wb_[warp].size() << " outstanding loads (the oldest "
                  "is " << await_wb_[warp].front().what << " to x"
                  << await_wb_[warp].front().dest << ")");
        if (slot == await_wb_[warp].end()) return;

        const ExpectWb& e = *slot;
        LSU_CHECK(dut.wbr_mask_q == e.mask,
                  "cycle " << cycle_ << ": " << e.what << " wrote back mask "
                  << hex(dut.wbr_mask_q) << ", not the load's active mask "
                  << hex(e.mask) << " (§5.2.1: expected_mask is latched at "
                  "claim)");

        int bad_lane = -1;
        for (int l = 0; l < kLanes; l++) {
            if (((e.mask >> l) & 1u) == 0u) continue;   // §2.6: inactive lanes
            if (e.skip[static_cast<size_t>(l)]) continue;   // §5.2: undefined
            if (dut.wbr_data_q[l] != e.word[static_cast<size_t>(l)]) {
                bad_lane = l;
                break;
            }
        }
        std::ostringstream os;
        if (bad_lane >= 0) {
            const size_t k = static_cast<size_t>(bad_lane);
            os << "cycle " << cycle_ << ": " << e.what << " (warp " << warp
               << ", x" << e.dest << ") returned " << hex(dut.wbr_data_q[bad_lane])
               << " for lane " << bad_lane << " at byte address "
               << hex(e.addr[k]) << ", not the reference's " << hex(e.word[k]);
        }
        LSU_CHECK(bad_lane < 0, os.str());

        if (dut.wbr_accept) {
            wb_count_++;
            wb_by_warp_[warp]++;
            if (slot != await_wb_[warp].begin()) {
                wb_out_of_order_++;
            }
            await_wb_[warp].erase(slot);
        }
    }

    // Every command beat the slave accepted since the last cycle: a read is one
    // op, a write is kBeats beats whose payload is applied to the physical
    // memory under its own byte enables.
    void drain_bus() {
        while (bus_seen_ < slave.accepted.size()) {
            const rtl_tb::AcceptedBeat& beat = slave.accepted[bus_seen_++];
            if (beat.is_read) {
                LSU_CHECK(beat.burstcount == static_cast<uint32_t>(kBeats),
                          "cycle " << cycle_ << ": a read burst at "
                          << hex(beat.addr) << " asked for " << beat.burstcount
                          << " beats, not " << kBeats);
                ops_.push_back({true, beat.addr, cycle_});
                continue;
            }
            if (wr_beat_ == 0) {
                wr_addr_ = beat.addr;
                wr_be_.fill(false);
                wr_data_.fill(0);
            }
            LSU_CHECK(beat.addr == wr_addr_,
                      "cycle " << cycle_ << ": write beat " << wr_beat_
                      << " of a burst moved from " << hex(wr_addr_) << " to "
                      << hex(beat.addr));
            for (int j = 0; j < 32; j++) {
                if (((beat.byteenable >> j) & 1u) == 0u) continue;
                const int idx = wr_beat_ * 32 + j;
                const uint8_t byte = static_cast<uint8_t>(
                    beat.wdata[static_cast<size_t>(j / 4)] >> (8 * (j % 4)));
                wr_be_[static_cast<size_t>(idx)] = true;
                wr_data_[static_cast<size_t>(idx)] = byte;
                phys_write(wr_addr_ + static_cast<uint32_t>(idx), byte);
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
        LSU_CHECK(it != exp_writes_.end(),
                  "cycle " << cycle_ << ": a write burst reached the port for "
                  "line " << hex(line) << ", which no store line group named");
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
            // §5.2: a byte the group's own lanes disagreed on is undefined, so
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
                   << " where the group's lanes named " << (it->be[k] ? 1 : 0)
                   << " (§5.3.2: the record carries exactly the bytes the "
                      "lanes named)";
            } else {
                os << "carried " << hex(wr_data_[k]) << " at byte " << bad
                   << ", not the store's " << hex(it->data[k]);
            }
        }
        LSU_CHECK(bad < 0, os.str());
        exp_writes_.erase(it);
    }

    Op cur_;
    int64_t present_cycle_ = -1;
    int wbr_wait_ = -1;
    size_t bus_seen_ = 0;
    int wr_beat_ = 0;
    uint32_t wr_addr_ = 0;
    std::array<bool, kLineBytes> wr_be_{};
    std::array<uint8_t, kLineBytes> wr_data_{};
};

// ---------------------------------------------------------------------------
// Operation builders. Every ACTIVE lane's effective address is naturally
// aligned for the access size (§2.1, the contract the AGU's producer owns) and
// lies in the reference window; inactive lanes are free to carry anything,
// which several scenarios exploit.
// ---------------------------------------------------------------------------
constexpr uint32_t kImm = 0x0000'0140u;   // a non-zero immediate throughout

uint32_t align_down(uint32_t addr, int size) {
    return addr & ~static_cast<uint32_t>(size_bytes(size) - 1);
}

Op mk_op(bool is_store, uint32_t warp, uint32_t dest, int size, bool sgn,
         uint32_t mask, const std::array<uint32_t, kLanes>& addr,
         uint32_t payload_seed, const char* what) {
    Op op;
    op.is_store = is_store;
    op.warp = warp;
    op.dest = dest;
    op.size = size;
    op.sgn = sgn;
    op.mask = mask;
    op.imm = kImm;
    op.what = what;
    for (int l = 0; l < kLanes; l++) {
        const size_t k = static_cast<size_t>(l);
        op.base[k] = addr[k] - kImm;
        op.stdata[k] = payload_seed ^ (0x0101'0101u * static_cast<uint32_t>(l + 1))
                       ^ (static_cast<uint32_t>(l) << 24);
    }
    return op;
}

// Rewrites `op`'s per-lane store data so every lane sharing an address carries
// the SAME word: lane l takes the datum of the lowest lane at its address. That
// is §5.2's carve-out, under which a same-byte collision is fully DEFINED and
// every check in this bench stays exact.
Op make_lanes_agree(Op op) {
    for (int l = 0; l < kLanes; l++) {
        for (int m = 0; m < l; m++) {
            if (op.eaddr(m) == op.eaddr(l)) {
                op.stdata[static_cast<size_t>(l)] =
                    op.stdata[static_cast<size_t>(m)];
                break;
            }
        }
    }
    return op;
}

// A fully coalesced access: every lane inside one line, lane l owning word l
// (and, for sub-word sizes, a distinct slot inside that word so nothing
// collides unless a scenario asks for it).
std::array<uint32_t, kLanes> addr_coalesced(uint32_t line, int size, int rot) {
    std::array<uint32_t, kLanes> a{};
    for (int l = 0; l < kLanes; l++) {
        const int src = (l + rot) & (kLanes - 1);
        const int within = size == 2 ? 0 : (size == 1 ? ((src & 1) << 1)
                                                      : (src & 3));
        a[static_cast<size_t>(l)] =
            line * kLineBytes + static_cast<uint32_t>(src * 4 + within);
    }
    return a;
}

// A fully scattered access: 32 distinct lines, so §5.2's election costs one
// line request per lane.
std::array<uint32_t, kLanes> addr_scattered(uint32_t base_line, uint32_t stride,
                                            int size) {
    std::array<uint32_t, kLanes> a{};
    for (int l = 0; l < kLanes; l++) {
        const uint32_t line = base_line + static_cast<uint32_t>(l) * stride;
        a[static_cast<size_t>(l)] = align_down(
            line * kLineBytes + static_cast<uint32_t>(l) * 4u, size);
    }
    return a;
}

// A partially grouped access: `per_group` consecutive lanes share a line, so a
// warp costs 32 / per_group line requests and lane index alone does not
// predict the grouping.
std::array<uint32_t, kLanes> addr_partial(uint32_t base_line, uint32_t stride,
                                          int per_group, int size) {
    std::array<uint32_t, kLanes> a{};
    for (int l = 0; l < kLanes; l++) {
        const uint32_t g = static_cast<uint32_t>(l / per_group);
        const uint32_t slot = static_cast<uint32_t>(l % per_group);
        a[static_cast<size_t>(l)] = align_down(
            (base_line + g * stride) * kLineBytes + slot * 4u, size);
    }
    return a;
}

}  // namespace

// ===========================================================================
// (a) Reset
// ===========================================================================
TEST_CASE("LsuCluster: reset leaves every face quiet and the cluster idle",
          "[rtl][lsu_cluster]") {
    Bench b(0x15'0001u);
    // The bus, the writeback face, the shared push face and `busy_q` stayed
    // quiet THROUGH reset (asserted in the constructor). Past it, the composed
    // quiescence condition must come up set — `st_idle` reduces registered
    // terms, and the cache's own `st_idle_q` needs the pipe's depth to publish
    // — and must then hold while nothing is presented.
    b.run(4);
    for (int i = 0; i < 16; i++) {
        LSU_CHECK(b.dut.st_idle != 0,
                  "cycle " << b.cycle_ << ": st_idle is clear in an idle "
                  "cluster");
        LSU_CHECK(b.dut.st_fifo_count_q == 0,
                  "cycle " << b.cycle_ << ": the decoupling FIFO reports "
                  << int(b.dut.st_fifo_count_q) << " entries with nothing "
                  "presented");
        LSU_CHECK(b.dut.st_l1_stall_q == 0,
                  "cycle " << b.cycle_ << ": st_l1_stall_q = "
                  << hex(b.dut.st_l1_stall_q) << " with nothing presented");
        LSU_CHECK(b.dut.busy_q == 0 && b.dut.wbr_valid_q == 0,
                  "cycle " << b.cycle_ << ": a face moved with no operation");
        LSU_CHECK(b.dut.avl_read == 0 && b.dut.avl_write == 0,
                  "cycle " << b.cycle_ << ": the Avalon face moved with no "
                  "operation");
        LSU_CHECK(b.dut.mem_rd_slot_staged == 0,
                  "cycle " << b.cycle_ << ": the shared read slot carries a "
                  "claim in an idle cluster");
        b.tick();
    }
    LSU_CHECK(b.ops_.empty(), "reset produced " << b.ops_.size()
                              << " bus operations");
}

// ===========================================================================
// (b) Fully coalesced round trips — the miss path and the hit path
// ===========================================================================
TEST_CASE("LsuCluster: a coalesced load misses, fetches once and returns its "
          "bytes", "[rtl][lsu_cluster]") {
    Bench b(0x15'0002u);
    const uint32_t line = kBaseLine + 3;

    Op ld = mk_op(false, 2, 7, 2, false, 0xFFFF'FFFFu,
                  addr_coalesced(line, 2, 0), 0, "the cold coalesced load");
    LSU_CHECK(Bench::line_requests(ld) == 1,
              "the coalesced load models " << Bench::line_requests(ld)
              << " line requests, not the one §5.2 promises");
    b.push(ld);
    b.settle_and_compare("the cold coalesced load");

    LSU_CHECK(b.reads() == 1, "the cold miss issued " << b.reads()
                              << " external reads, not one");
    LSU_CHECK(b.ops_[0].addr == line * kLineBytes,
              "the fetch went to " << hex(b.ops_[0].addr) << ", not the line's "
              << hex(line * kLineBytes));
    LSU_CHECK(b.writes() == 0, "a load produced " << b.writes()
                               << " write bursts");
    LSU_CHECK(b.wb_count_ == 1, "the load produced " << b.wb_count_
                                << " writeback packets, not one");

    // The same line, a different lane->byte mapping and a partial mask: what is
    // checked now is extraction out of the RESIDENT line, not a replay.
    b.push(mk_op(false, 3, 9, 2, false, 0x0F0F'0F0Fu,
                 addr_coalesced(line, 2, 5), 0, "the coalesced load hit"));
    b.settle_and_compare("the coalesced load hit");
    LSU_CHECK(b.reads() == 1,
              "the hit issued " << (b.reads() - 1) << " external reads (§5.3: "
              "the line is present)");
    LSU_CHECK(b.wb_count_ == 2, "the hit produced no writeback packet");
}

TEST_CASE("LsuCluster: a coalesced store writes around, then lands on a hit",
          "[rtl][lsu_cluster]") {
    Bench b(0x15'0003u);
    const uint32_t line = kBaseLine + 0x2Au;

    // Write-around: a store miss allocates nothing and fetches nothing.
    b.push(mk_op(true, 1, 0, 2, false, 0xFFFF'FFFFu,
                 addr_coalesced(line, 2, 0), 0x1111'0000u,
                 "the written-around coalesced store"));
    b.settle_and_compare("the written-around store");
    LSU_CHECK(b.reads() == 0,
              "the store miss issued " << b.reads() << " external reads (§5.3: "
              "a store miss allocates nothing and fetches nothing)");
    LSU_CHECK(b.writes_of(line) == 1,
              "the store produced " << b.writes_of(line)
              << " write bursts for its line, not one");

    // The line is not resident, so a load of it must MISS — and must return the
    // written-through bytes (§5.4's store->load closure at the port).
    b.push(mk_op(false, 1, 4, 2, false, 0xFFFF'FFFFu,
                 addr_coalesced(line, 2, 0), 0, "the load behind the store"));
    b.settle_and_compare("the load behind the write-around");
    LSU_CHECK(b.reads_of(line) == 1,
              "the load after a written-around store hit in the cache instead "
              "of fetching (" << b.reads_of(line) << " fetches)");

    // Now the line IS resident: a second store hits, writes through, and a
    // read-back sees it without a new fetch.
    b.push(mk_op(true, 1, 0, 2, false, 0xFFFF'FFFFu,
                 addr_coalesced(line, 2, 11), 0x2222'0000u,
                 "the coalesced store hit"));
    b.push(mk_op(false, 1, 5, 2, false, 0xFFFF'FFFFu,
                 addr_coalesced(line, 2, 0), 0, "the read-back hit"));
    b.settle_and_compare("the store hit and its read-back");
    LSU_CHECK(b.reads_of(line) == 1,
              "the read-back re-fetched the line " << (b.reads_of(line) - 1)
              << " times, so the store hit did not land in the array");
    LSU_CHECK(b.writes_of(line) == 2,
              "the two stores produced " << b.writes_of(line)
              << " write bursts");
}

// ===========================================================================
// (c) Fully scattered and partially grouped operations
// ===========================================================================
TEST_CASE("LsuCluster: a fully scattered load costs one line request per lane",
          "[rtl][lsu_cluster]") {
    Bench b(0x15'0004u);
    // Stride 5 lines so no two lanes alias a line AND the 32 lines land in
    // different sets, keeping every fetch a distinct cold miss.
    Op ld = mk_op(false, 0, 12, 2, false, 0xFFFF'FFFFu,
                  addr_scattered(kBaseLine + 0x100u, 5u, 2), 0,
                  "the fully scattered load");
    LSU_CHECK(Bench::line_requests(ld) == 32,
              "the scattered load models " << Bench::line_requests(ld)
              << " line requests, not 32");
    b.push(ld);
    b.settle_and_compare("the fully scattered load", 40000);

    LSU_CHECK(b.reads() == 32,
              "the scattered load fetched " << b.reads() << " lines, not the "
              "32 distinct lines its lanes named");
    LSU_CHECK(b.wb_count_ == 1,
              "the scattered load produced " << b.wb_count_ << " writeback "
              "packets: §5.2.1's gather buffer is the ONE assembly point, "
              "however many lines a load touches");
}

TEST_CASE("LsuCluster: a fully scattered store writes every line it named",
          "[rtl][lsu_cluster]") {
    Bench b(0x15'0005u);
    Op st = mk_op(true, 4, 0, 2, false, 0xFFFF'FFFFu,
                  addr_scattered(kBaseLine + 0x200u, 7u, 2), 0x7777'0000u,
                  "the fully scattered store");
    LSU_CHECK(Bench::line_requests(st) == 32,
              "the scattered store models " << Bench::line_requests(st)
              << " line requests, not 32");
    b.push(st);
    b.settle_and_compare("the fully scattered store", 40000);
    LSU_CHECK(b.writes() == 32,
              "the scattered store produced " << b.writes()
              << " write bursts, not the 32 lines its lanes named");
    LSU_CHECK(b.reads() == 0,
              "the scattered store fetched " << b.reads() << " lines");
}

TEST_CASE("LsuCluster: partially grouped warps cost one request per unique line",
          "[rtl][lsu_cluster]") {
    Bench b(0x15'0006u);
    struct Arm {
        int per_group;
        int expect;
        const char* what;
    };
    const Arm arms[] = {
        {8, 4, "the four-group load"},
        {4, 8, "the eight-group load"},
        {2, 16, "the sixteen-group load"},
    };
    uint32_t line = kBaseLine + 0x300u;
    int expect_reads = 0;
    for (const Arm& a : arms) {
        Op ld = mk_op(false, 5, 6, 2, false, 0xFFFF'FFFFu,
                      addr_partial(line, 3u, a.per_group, 2), 0, a.what);
        LSU_CHECK(Bench::line_requests(ld) == a.expect,
                  a.what << " models " << Bench::line_requests(ld)
                  << " line requests, not " << a.expect);
        b.push(ld);
        b.settle_and_compare(a.what, 40000);
        expect_reads += a.expect;
        LSU_CHECK(b.reads() == expect_reads,
                  a.what << " left the fetch count at " << b.reads()
                  << ", not " << expect_reads);
        LSU_CHECK(b.wb_count_ == 1 + static_cast<uint64_t>(&a - &arms[0]),
                  a.what << " did not produce exactly one writeback packet");
        line += 0x80u;
    }
}

// ===========================================================================
// (d) Divergent masks: the all-inactive operation, and single-lane operations
// ===========================================================================
TEST_CASE("LsuCluster: a fully inactive load requests nothing and claims "
          "nothing", "[rtl][lsu_cluster]") {
    Bench b(0x15'0007u);
    const uint32_t line = kBaseLine + 0x400u;

    // Every lane's address is out of the reference window, so a line request
    // that escaped the residual seed would be caught as a fault rather than
    // merely as a wrong count.
    std::array<uint32_t, kLanes> junk{};
    for (int l = 0; l < kLanes; l++) {
        junk[static_cast<size_t>(l)] = 0x7000'0000u + static_cast<uint32_t>(l) * 4u;
    }
    b.push(mk_op(false, 6, 11, 2, false, 0x0000'0000u, junk, 0,
                 "the fully inactive load"));
    b.settle_and_compare("the fully inactive load");
    LSU_CHECK(b.ops_.empty(),
              "the fully inactive load produced " << b.ops_.size()
              << " bus operations (§5.2: the residual seeds from the ACTIVE "
              "mask, so there is nothing to request)");
    LSU_CHECK(b.wb_count_ == 0,
              "the fully inactive load produced a writeback packet");

    // The proof that no gather buffer was claimed and leaked: the SAME warp's
    // next load would block forever at §5.2.1's claim gate if one had been.
    b.push(mk_op(false, 6, 12, 2, false, 0xFFFF'FFFFu,
                 addr_coalesced(line, 2, 0), 0, "the load after the inactive one"));
    b.settle_and_compare("the load after the fully inactive one");
    LSU_CHECK(b.wb_count_ == 1,
              "the load after a fully inactive one did not complete, so the "
              "inactive load leaked a gather claim");

    // A fully inactive STORE is the same statement on the write path.
    b.push(mk_op(true, 6, 0, 2, false, 0x0000'0000u, junk, 0xFEED'0000u,
                 "the fully inactive store"));
    b.settle_and_compare("the fully inactive store");
    LSU_CHECK(b.writes() == 0,
              "the fully inactive store produced " << b.writes()
              << " write bursts");
}

TEST_CASE("LsuCluster: single-lane and sparse masks complete on their own lanes",
          "[rtl][lsu_cluster]") {
    Bench b(0x15'0008u);
    const uint32_t line = kBaseLine + 0x420u;

    // Inactive lanes carry addresses in a DIFFERENT, never-fetched line, so a
    // residual that failed to exclude them would fetch a line the counts see.
    std::array<uint32_t, kLanes> a = addr_coalesced(line, 2, 0);
    const uint32_t decoy = kBaseLine + 0x421u;
    for (int l = 0; l < kLanes; l++) {
        if (l == 0 || l == 17 || l == 31) continue;
        a[static_cast<size_t>(l)] = decoy * kLineBytes
                                    + static_cast<uint32_t>(l) * 4u;
    }
    const uint32_t mask = (1u << 0) | (1u << 17) | (1u << 31);
    Op ld = mk_op(false, 7, 3, 2, false, mask, a, 0, "the three-lane load");
    LSU_CHECK(Bench::line_requests(ld) == 1,
              "the three-lane load models " << Bench::line_requests(ld)
              << " line requests");
    b.push(ld);

    // A single active lane: one slot, one line request, one writeback.
    std::array<uint32_t, kLanes> a2 = a;
    b.push(mk_op(false, 7, 4, 2, false, 1u << 17, a2, 0, "the single-lane load"));
    b.settle_and_compare("the sparse loads");

    LSU_CHECK(b.reads_of(decoy) == 0,
              "an inactive lane's stale address caused " << b.reads_of(decoy)
              << " fetches (§5.2: inactive lanes generate no line request)");
    LSU_CHECK(b.reads_of(line) == 1,
              "the sparse loads fetched their line " << b.reads_of(line)
              << " times");
    LSU_CHECK(b.wb_count_ == 2, "the two sparse loads produced " << b.wb_count_
                                << " writeback packets");

    // The same on the store side: a sparse store must write exactly its lanes'
    // bytes and nothing else, which `exp_writes_` compares byte for byte.
    b.push(mk_op(true, 7, 0, 2, false, mask, a, 0x3333'0000u,
                 "the three-lane store"));
    b.settle_and_compare("the sparse store");
}

// ===========================================================================
// (e) Sub-word sizes and sign extension, end to end
// ===========================================================================
TEST_CASE("LsuCluster: sub-word loads are sized and sign-extended per lane",
          "[rtl][lsu_cluster]") {
    Bench b(0x15'0009u);
    struct Arm {
        int size;
        bool sgn;
        const char* what;
    };
    const Arm arms[] = {
        {0, true,  "LB"},
        {0, false, "LBU"},
        {1, true,  "LH"},
        {1, false, "LHU"},
        {2, false, "LW"},
    };
    uint32_t line = kBaseLine + 0x500u;
    uint64_t n = 0;
    for (const Arm& a : arms) {
        // A rotation per arm so the lane->byte mapping differs from the
        // previous one and a stale extraction cannot pass.
        b.push(mk_op(false, static_cast<uint32_t>(n % kWarps), 8, a.size, a.sgn,
                     0xFFFF'FFFFu, addr_coalesced(line, a.size,
                                                  static_cast<int>(n) * 3),
                     0, a.what));
        b.settle_and_compare(a.what);
        n++;
        LSU_CHECK(b.wb_count_ == n, a.what << " produced " << b.wb_count_
                                    << " writeback packets, not " << n);
        line += 0x40u;
    }
    LSU_CHECK(b.reads() == 5, "the five sub-word loads took " << b.reads()
                              << " fetches, not five");
}

TEST_CASE("LsuCluster: sub-word stores merge under byte enables",
          "[rtl][lsu_cluster]") {
    Bench b(0x15'000Au);
    const uint32_t line = kBaseLine + 0x560u;

    // SB then SH into the same resident line, then a word load that reads the
    // merge back. Every byte no lane named must keep its stored value, which
    // both the burst comparison and the final image equality check.
    b.push(mk_op(false, 0, 2, 2, false, 0xFFFF'FFFFu,
                 addr_coalesced(line, 2, 0), 0, "the priming load"));
    b.settle_and_compare("the priming load");

    b.push(mk_op(true, 0, 0, 0, false, 0xAAAA'AAAAu,
                 addr_coalesced(line, 0, 0), 0x4444'0000u, "the SB store"));
    b.push(mk_op(true, 1, 0, 1, false, 0x5555'5555u,
                 addr_coalesced(line, 1, 3), 0x5555'0000u, "the SH store"));
    b.push(mk_op(false, 2, 3, 2, false, 0xFFFF'FFFFu,
                 addr_coalesced(line, 2, 0), 0, "the merged read-back"));
    b.push(mk_op(false, 3, 4, 0, true, 0xFFFF'FFFFu,
                 addr_coalesced(line, 0, 7), 0, "the merged byte read-back"));
    b.settle_and_compare("the sub-word store merge");
    LSU_CHECK(b.reads_of(line) == 1,
              "the sub-word merge re-fetched its line " << (b.reads_of(line) - 1)
              << " times");
}

// ===========================================================================
// (f) §5.2's same-byte store collisions
// ===========================================================================

TEST_CASE("LsuCluster: colliding store lanes store an agreed value and leave a "
          "disagreed one undefined",
          "[rtl][lsu_cluster]") {
    Bench b(0x15'000Bu);

    // Lanes 16..31 name the same words as lanes 0..15, and ACROSS BEATS, since
    // a line-port beat carries eight lanes and the two contenders for a byte
    // are always in different beats.
    const uint32_t line = kBaseLine + 0x600u;
    std::array<uint32_t, kLanes> a{};
    for (int l = 0; l < kLanes; l++) {
        a[static_cast<size_t>(l)] =
            line * kLineBytes + static_cast<uint32_t>((l & 15) * 4);
    }
    // AGREED: §5.2's carve-out. Nothing is masked — the write burst's payload,
    // the read-back's lane values and the final memory comparison are all
    // exact, so a merge that dropped one contender or mixed the two into a byte
    // neither wrote fails on the value.
    b.push(mk_op(false, 0, 2, 2, false, 0xFFFF'FFFFu,
                 addr_coalesced(line, 2, 0), 0, "the priming load"));
    b.push(make_lanes_agree(mk_op(true, 1, 0, 2, false, 0xFFFF'FFFFu, a,
                                  0xDEAD'0000u,
                                  "the agreeing colliding word store")));
    b.push(mk_op(false, 2, 3, 2, false, 0xFFFF'FFFFu,
                 addr_coalesced(line, 2, 0), 0, "the collision read-back"));
    b.settle_and_compare("the agreeing colliding store");

    // DISAGREED, on a line of its own: those 64 bytes are undefined and their
    // values go unchecked. What is still pinned is everything else — the
    // burst's byte enables are compared to the lanes' named set byte for byte
    // inside match_write, so a contended byte that stopped being written fails
    // there, and the read-back must return the 64 bytes NO lane named exactly.
    const uint32_t line_ne = kBaseLine + 0x602u;
    std::array<uint32_t, kLanes> a_ne{};
    for (int l = 0; l < kLanes; l++) {
        a_ne[static_cast<size_t>(l)] =
            line_ne * kLineBytes + static_cast<uint32_t>((l & 15) * 4);
    }
    b.push(mk_op(false, 3, 2, 2, false, 0xFFFF'FFFFu,
                 addr_coalesced(line_ne, 2, 0), 0, "the third priming load"));
    b.push(mk_op(true, 4, 0, 2, false, 0xFFFF'FFFFu, a_ne, 0xBEEF'0000u,
                 "the disagreeing colliding word store"));
    b.push(mk_op(false, 5, 3, 2, false, 0xFFFF'FFFFu,
                 addr_coalesced(line_ne, 2, 0), 0,
                 "the disagreeing collision read-back"));
    b.settle_and_compare("the disagreeing colliding store");

    // Same word, DIFFERENT bytes: not a collision at all, so every lane must
    // land and none may be lost to a whole-word overwrite. The lanes that DO
    // repeat a byte are made to agree, so this case stays fully defined and
    // says only what it is about.
    const uint32_t line2 = kBaseLine + 0x601u;
    std::array<uint32_t, kLanes> a2{};
    for (int l = 0; l < kLanes; l++) {
        // Eight lanes per word, four of them naming distinct bytes of it and
        // the other four repeating those bytes.
        a2[static_cast<size_t>(l)] = line2 * kLineBytes
                                     + static_cast<uint32_t>((l / 8) * 4 + (l % 4));
    }
    b.push(mk_op(false, 6, 4, 2, false, 0xFFFF'FFFFu,
                 addr_coalesced(line2, 2, 0), 0, "the second priming load"));
    b.push(make_lanes_agree(mk_op(true, 7, 0, 0, false, 0xFFFF'FFFFu, a2,
                                  0x9999'0000u,
                                  "the byte-interleaved store")));
    b.push(mk_op(false, 0, 5, 2, false, 0xFFFF'FFFFu,
                 addr_coalesced(line2, 2, 0), 0, "the byte-interleave read-back"));
    b.settle_and_compare("the byte-interleaved store");
}

// ===========================================================================
// (g) §5.2.1's x0 drop
// ===========================================================================
TEST_CASE("LsuCluster: an x0 load executes in full and writes back nothing",
          "[rtl][lsu_cluster]") {
    Bench b(0x15'000Cu);
    const uint32_t line = kBaseLine + 0x700u;

    b.push(mk_op(false, 2, 0, 2, false, 0xFFFF'FFFFu,
                 addr_coalesced(line, 2, 0), 0, "the x0 load"));
    b.settle_and_compare("the x0 load");
    LSU_CHECK(b.reads_of(line) == 1,
              "the x0 load fetched its line " << b.reads_of(line)
              << " times: §5.2.1 elides the register write, not the access");
    LSU_CHECK(b.wb_count_ == 0,
              "the x0 load produced " << b.wb_count_ << " writeback packets "
              "(§5.2.1: a completed x0 buffer is dropped without ever "
              "requesting)");

    // The buffer was RELEASED by the drop, not left claimed: the same warp's
    // next load must complete, and it must see the line as resident.
    b.push(mk_op(false, 2, 6, 2, false, 0xFFFF'FFFFu,
                 addr_coalesced(line, 2, 9), 0, "the load after the x0 load"));
    // Interleave real loads from other warps so the drop's refusal to advance
    // the round-robin pointer is exercised alongside real releases.
    b.push(mk_op(false, 3, 7, 2, false, 0xFFFF'FFFFu,
                 addr_coalesced(line, 2, 1), 0, "warp 3's load"));
    b.push(mk_op(false, 4, 0, 2, false, 0xFFFF'FFFFu,
                 addr_coalesced(line, 2, 2), 0, "warp 4's x0 load"));
    b.push(mk_op(false, 5, 8, 2, false, 0xFFFF'FFFFu,
                 addr_coalesced(line, 2, 3), 0, "warp 5's load"));
    b.settle_and_compare("the loads around the x0 drops");
    LSU_CHECK(b.wb_count_ == 3,
              "the three non-x0 loads produced " << b.wb_count_
              << " writeback packets");
    LSU_CHECK(b.reads_of(line) == 1,
              "the follow-on loads re-fetched the line");
}

// ===========================================================================
// (h) The same-warp gather hazard (§5.2.1's structural stall), at ENTRIES
// buffers per warp: it takes MORE THAN ENTRIES outstanding loads of one warp
// to reach it, which is the whole point of the geometry.
// ===========================================================================
TEST_CASE("LsuCluster: same-warp loads past the entry set stall at the gather "
          "file", "[rtl][lsu_cluster]") {
    Bench b(0x15'000Du);
    // Long holds on the writeback face keep claimed entries claimed: an entry
    // frees only when its packet is accepted (§5.2.1), so this is what lets a
    // warp's set fill rather than recycling one entry.
    b.wb_accept_delay_ = 24;

    const uint32_t l0 = kBaseLine + 0x800u;
    // TWICE the entry count of loads from ONE warp, interleaved with stores
    // from the same warp, all issued at the AGU's maximum rate. The first four
    // claim the warp's four buffers; every one after that waits for a release,
    // and — because §5.2.1's gate is tested on the FIFO's meta head before the
    // pull — waits IN THE DECOUPLING FIFO, which is the one part of the hazard
    // observable at this node's ports.
    constexpr int kSameWarpLoads = 8;
    for (int i = 0; i < kSameWarpLoads; i++) {
        b.push(mk_op(false, 1, static_cast<uint32_t>(10 + i), 2, false,
                     0xFFFF'FFFFu, addr_coalesced(l0 + static_cast<uint32_t>(i),
                                                  2, i),
                     0, "a same-warp load"));
        b.push(mk_op(true, 1, 0, 2, false, 0xFFFF'FFFFu,
                     addr_coalesced(l0 + static_cast<uint32_t>(i), 2, i + 1),
                     0x5A5A'0000u + static_cast<uint32_t>(i),
                     "a same-warp store"));
    }
    b.settle_and_compare("the same-warp load/store train", 40000);

    // Every load's packet arrived and carried its own load's data. What is NOT
    // asserted here is the ORDER between them: §5.2.1 retains ordering within
    // one gather entry and imposes none across a warp's entries, so a later
    // load may retire first — which is why the writeback checker attributes a
    // packet by its destination register (§8's WAW gate) rather than by
    // position in a queue.
    LSU_CHECK(b.wb_count_ == kSameWarpLoads,
              "the " << kSameWarpLoads << " same-warp loads produced "
              << b.wb_count_ << " writeback packets");
    LSU_CHECK(b.wb_by_warp_[1] == static_cast<uint64_t>(kSameWarpLoads),
              "warp 1 received " << b.wb_by_warp_[1] << " of its "
              << kSameWarpLoads << " writeback packets");
    // The claim gate sits BEFORE the pull (§5.2), so a load blocked on a full
    // entry set leaves its entry sitting in the decoupling FIFO.
    LSU_CHECK(b.max_fifo_ >= 2,
              "the decoupling FIFO peaked at " << b.max_fifo_ << " entries, so "
              "the gather hazard never left a backlog queued behind it");
    LSU_CHECK(b.fifo_held_cycles_ >= 100,
              "the decoupling FIFO held an entry on only "
              << b.fifo_held_cycles_ << " cycles, so nothing was ever actually "
              "held up at the claim gate");
}

// ===========================================================================
// (i) Program order within a warp: a load behind a store to the same line
// ===========================================================================
TEST_CASE("LsuCluster: same-line load/store interleavings hold program order",
          "[rtl][lsu_cluster]") {
    Bench b(0x15'000Eu);
    const uint32_t line = kBaseLine + 0x900u;

    // Alternating store/load on one line, each load reading the bytes the store
    // before it wrote (§5.4 through the port and through the array alike). The
    // loads' expectations are snapshotted at their program points, so a machine
    // that let one slip past its store fails on data.
    for (int i = 0; i < 6; i++) {
        b.push(mk_op(true, 0, 0, 2, false, 0xFFFF'FFFFu,
                     addr_coalesced(line, 2, i),
                     0x1000'0000u * static_cast<uint32_t>(i + 1),
                     "an interleaved store"));
        b.push(mk_op(false, 0, 13, 2, false, 0xFFFF'FFFFu,
                     addr_coalesced(line, 2, i + 1), 0,
                     "an interleaved load"));
    }
    b.settle_and_compare("the same-line interleaving", 40000);
    LSU_CHECK(b.wb_count_ == 6,
              "the six interleaved loads produced " << b.wb_count_
              << " writeback packets");
    LSU_CHECK(b.writes_of(line) == 6,
              "the six interleaved stores produced " << b.writes_of(line)
              << " write bursts");
}

// ===========================================================================
// (j) Multi-warp interleaving under a delayed writeback arbiter
// ===========================================================================
TEST_CASE("LsuCluster: all eight warps assemble and release independently",
          "[rtl][lsu_cluster]") {
    Bench b(0x15'000Fu);
    b.wb_accept_delay_ = 20;   // requests stand for a long time before accept

    // Every warp gets a load whose lines are SCATTERED differently, so the
    // gathers complete out of order across warps while the round-robin release
    // serializes the writeback face. A cross-row leak in the value RAM, or a
    // completion attributed to the wrong tag, separates the packets from their
    // warps here.
    for (uint32_t w = 0; w < kWarps; w++) {
        const int per_group = 1 << (w % 3u);   // 1, 2 or 4 lanes per line
        b.push(mk_op(false, w, 14 + w, 2, false, 0xFFFF'FFFFu,
                     addr_partial(kBaseLine + 0xA00u + w * 0x40u, 3u,
                                  per_group, 2),
                     0, "a per-warp scattered load"));
    }
    // A second round, so every warp re-claims its buffer after a real release.
    for (uint32_t w = 0; w < kWarps; w++) {
        b.push(mk_op(false, w, 22 + w, 1, true, 0x0F0F'0F0Fu,
                     addr_coalesced(kBaseLine + 0xB00u + w, 1,
                                    static_cast<int>(w)),
                     0, "a per-warp coalesced half load"));
    }
    b.settle_and_compare("the eight-warp interleaving", 60000);

    LSU_CHECK(b.wb_count_ == 2u * kWarps,
              "the sixteen multi-warp loads produced " << b.wb_count_
              << " writeback packets");
    for (uint32_t w = 0; w < kWarps; w++) {
        LSU_CHECK(b.wb_by_warp_[w] == 2,
                  "warp " << w << " received " << b.wb_by_warp_[w]
                  << " of its two writeback packets: the round-robin release "
                  "must reach every buffer");
    }
    LSU_CHECK(b.wbr_hold_cycles_ > 0,
              "no writeback request was ever held, so the arbiter's hold was "
              "never exercised");
}

// ===========================================================================
// (k) The decoupling FIFO's entry gate (§5.1)
// ===========================================================================
TEST_CASE("LsuCluster: the entry gate backpressures the AGU without losing an "
          "operation", "[rtl][lsu_cluster]") {
    Bench b(0x15'0010u);

    // Scattered loads cost 32 line requests each, so the cache drains far more
    // slowly than the AGU fills: the FIFO reaches its architectural depth and
    // the AGU parks in WAIT with `busy_q` held, which is the deferral the entry
    // gate exists to produce. Every operation must still land, in order, and
    // with exactly its own bytes.
    constexpr int kOps = 10;
    for (int i = 0; i < kOps; i++) {
        const uint32_t w = static_cast<uint32_t>(i % kWarps);
        b.push(mk_op(false, w, 20 + w, 2, false, 0xFFFF'FFFFu,
                     addr_partial(kBaseLine + 0xC00u + static_cast<uint32_t>(i),
                                  17u, 4, 2),
                     0, "a backpressured load"));
    }
    b.settle_and_compare("the backpressured train", 80000);

    LSU_CHECK(b.wb_count_ == kOps,
              "the backpressured train produced " << b.wb_count_
              << " writeback packets, not " << kOps);
    LSU_CHECK(b.max_fifo_ == kFifoEntries,
              "the decoupling FIFO peaked at " << b.max_fifo_ << " of its "
              << kFifoEntries << " entries, so the entry gate was never "
              "reached");
    LSU_CHECK(b.defer_cycles_ > 0,
              "the AGU was never busy while the FIFO was full, so the walk was "
              "never deferred by the entry gate (§5.1)");
    LSU_CHECK(b.max_busy_run_ > kAgenBeats,
              "the longest `busy_q` run was " << b.max_busy_run_ << " cycles, "
              "no longer than a walk, so no operation was ever held waiting");
}

// ===========================================================================
// (l) The shared-memory fork (§2.4 routing)
// ===========================================================================
TEST_CASE("LsuCluster: a shared-memory operation leaves by the shared face "
          "only", "[rtl][lsu_cluster]") {
    Bench b(0x15'0011u);
    const uint32_t line = kBaseLine + 0xD00u;

    Op sh = mk_op(false, 3, 9, 2, false, 0xFFFF'FFFFu,
                  addr_coalesced(line, 2, 0), 0, "the shared-memory load");
    sh.is_shared = true;
    b.push(sh);
    b.settle_and_compare("the shared-memory operation");

    LSU_CHECK(b.s_beat_pushes_ == kAgenBeats,
              "the shared operation pushed " << b.s_beat_pushes_
              << " beat records on the shared face, not " << kAgenBeats);
    LSU_CHECK(b.s_meta_pushes_ == 1,
              "the shared operation pushed " << b.s_meta_pushes_
              << " meta records on the shared face, not one");
    LSU_CHECK(b.ops_.empty(),
              "the shared operation produced " << b.ops_.size()
              << " global bus operations (§2.4 routes it to the scratchpad's "
              "own queue)");
    LSU_CHECK(b.wb_count_ == 0,
              "the shared operation produced a global writeback packet");
    LSU_CHECK(b.dut.st_fifo_count_q == 0,
              "the shared operation left " << int(b.dut.st_fifo_count_q)
              << " entries in the GLOBAL decoupling FIFO");

    // The global path is untouched and still works, and the same warp's global
    // load is not blocked by anything the shared operation left behind.
    b.push(mk_op(false, 3, 10, 2, false, 0xFFFF'FFFFu,
                 addr_coalesced(line, 2, 0), 0, "the global load after it"));
    b.settle_and_compare("the global load after a shared operation");
    LSU_CHECK(b.wb_count_ == 1,
              "the global load after a shared operation did not complete");
    LSU_CHECK(b.s_beat_pushes_ == kAgenBeats,
              "a global operation pushed onto the shared face");
}

// ===========================================================================
// (m) The §5.3.3 retry path, driven by the real producer
// ===========================================================================
// The single interaction this composition exists to check hardest: every leaf
// suite below drove the cache's client face from a scripted stub, so the
// coalescer's RETRY RE-PRESENTATION has never met a cache that actually issues
// LINE_PINNED and TAG_STALE. Two failure modes are specific to that meeting and
// invisible anywhere else. A coalescer that advanced its residual on a retry
// would silently drop a group: its load's gather buffer would never complete
// (the settle times out) and its store's bytes would never reach the port (the
// image comparison separates). A coalescer that re-presented an ALREADY RETIRED
// command would double it: a second write burst arrives for a line group no
// store named, which `match_write` reports on the spot.
//
// The stimulus is a direct-mapped thrash — four aliases of ONE set, so every
// access evicts the previous one, with four MSHRs and heavy chaining — mixed
// across warps and across grouping shapes so a retry lands on multi-group
// operations too, where losing one group is survivable-looking but wrong.
TEST_CASE("LsuCluster: a set thrash exercises the retry path byte-exactly",
          "[rtl][lsu_cluster]") {
    Bench b(0x15'0014u);
    b.wb_accept_delay_ = 4;

    const uint32_t set_base = kBaseLine + 0x40u;
    const uint32_t alias[4] = {set_base, set_base + 256u, set_base + 512u,
                               set_base + 768u};
    for (int i = 0; i < 4; i++) {
        LSU_CHECK((alias[i] & kSetMask) == (alias[0] & kSetMask),
                  "the thrash pool's alias " << i << " does not share the "
                  "set");
    }

    std::mt19937 rng(0x7417'A5C0u);
    constexpr int kOps = 80;
    for (int i = 0; i < kOps; i++) {
        const uint32_t w = static_cast<uint32_t>(i % kWarps);
        const uint32_t line = alias[rng() % 4u];
        const bool is_store = (rng() % 100u) < 45u;
        const int size = static_cast<int>(rng() % 3u);
        std::array<uint32_t, kLanes> a;
        if ((rng() % 3u) == 0u) {
            // A multi-group operation whose groups all land in ONE set, so a
            // retry can strike any of them and a lost group is a lost line.
            for (int l = 0; l < kLanes; l++) {
                a[static_cast<size_t>(l)] = align_down(
                    alias[l % 4] * kLineBytes + static_cast<uint32_t>((l / 4) * 4),
                    size);
            }
        } else {
            a = addr_coalesced(line, size, static_cast<int>(rng() % 32u));
        }
        uint32_t mask = rng() | (1u << (rng() % 32u));   // never empty
        b.push(mk_op(is_store, w, is_store ? 0u : (1u + rng() % 30u), size,
                     (rng() & 1u) != 0u, mask, a, rng(),
                     is_store ? "a thrashing store" : "a thrashing load"));
    }
    b.settle_and_compare("the set thrash", 200000);

    // The thrash's stimulus is byte-disjoint by construction; the guard turns
    // that from a property of today's generator into a checked claim — a
    // future stimulus change producing disagreeing collisions must FAIL here,
    // not silently widen the masked set.
    LSU_CHECK(b.undef_bytes_ == 0u,
              "the set thrash masked " << b.undef_bytes_
              << " bytes; its stimulus must stay collision-free");
    LSU_CHECK(b.accepts_ == static_cast<uint64_t>(kOps),
              "the thrash accepted " << b.accepts_ << " of " << kOps
              << " operations");
    // The pool aliases one set, so every access to a different alias must have
    // evicted and re-fetched: a fetch count near the load count is the evidence
    // that the retry paths were actually reached rather than stepped around.
    LSU_CHECK(b.reads() >= 30,
              "the thrash produced only " << b.reads() << " fetches, so its "
              "aliases were not evicting each other");
    LSU_CHECK(b.writes() >= 20,
              "the thrash produced only " << b.writes() << " write bursts");
}

// ===========================================================================
// (n) The pinned end-to-end latencies
// ===========================================================================
TEST_CASE("LsuCluster: the composed end-to-end latencies are what they are",
          "[rtl][lsu_cluster]") {
    Bench b(0x15'0012u);
    const uint32_t miss_line = kBaseLine + 0xE00u;
    const uint32_t hit_line = kBaseLine + 0xE40u;
    const uint32_t store_line = kBaseLine + 0xE80u;

    // Every measurement starts from full quiescence, so the AGU accepts on the
    // cycle it is presented and no arbitration is contended.
    b.settle("the initial quiescence");

    // 1. A cold coalesced load miss: accept -> the fetch at the Avalon face.
    //    This is the whole front end (walk, FIFO, unload, election) plus the
    //    cache's miss path — the composed form of the pull-to-first-request
    //    count in lsu_coalescer's header.
    b.arm_events();
    b.push(mk_op(false, 0, 2, 2, false, 0xFFFF'FFFFu,
                 addr_coalesced(miss_line, 2, 0), 0, "the timed miss"));
    b.settle_and_compare("the timed miss");
    const int64_t d_fetch = b.ev_first_read_ - b.last_accept_;
    const int64_t d_wb_miss = b.ev_first_wbr_ - b.last_accept_;
    LSU_CHECK(d_fetch == kAcceptToFirstFetch,
              "accept -> the first line request's external fetch measured "
              << d_fetch << " cycles, not the pinned "
              << kAcceptToFirstFetch);
    LSU_CHECK(d_wb_miss == kAcceptToWbMiss,
              "accept -> the writeback request of a cold miss measured "
              << d_wb_miss << " cycles, not the pinned " << kAcceptToWbMiss
              << " (at a fixed slave read latency of " << kReadDelay << ")");

    // 2. The same line, now resident: accept -> the writeback request.
    b.arm_events();
    b.push(mk_op(false, 1, 3, 2, false, 0xFFFF'FFFFu,
                 addr_coalesced(miss_line, 2, 0), 0, "the timed hit"));
    b.settle_and_compare("the timed hit");
    const int64_t d_wb_hit = b.ev_first_wbr_ - b.last_accept_;
    LSU_CHECK(d_wb_hit == kAcceptToWbHit,
              "accept -> the writeback request of a load hit measured "
              << d_wb_hit << " cycles, not the pinned " << kAcceptToWbHit);
    LSU_CHECK(b.ev_first_read_ < 0, "the timed hit fetched a line");

    // 3. A coalesced store: accept -> its write-through burst at the port.
    b.arm_events();
    b.push(mk_op(true, 2, 0, 2, false, 0xFFFF'FFFFu,
                 addr_coalesced(store_line, 2, 0), 0x6666'0000u,
                 "the timed store"));
    b.settle_and_compare("the timed store");
    const int64_t d_store = b.ev_first_write_ - b.last_accept_;
    LSU_CHECK(d_store == kAcceptToStoreBurst,
              "accept -> the store's write burst measured " << d_store
              << " cycles, not the pinned " << kAcceptToStoreBurst);

    // The hit-path number must be the load-miss number less the fetch's own
    // round trip; stated as an inequality only, because the fetch's length is
    // the slave's parameter and not this node's property.
    LSU_CHECK(kAcceptToWbHit < kAcceptToWbMiss,
              "a hit cannot cost at least as much as a miss");
    // Untouched by the measurements: the hit line is still cold.
    LSU_CHECK(b.reads_of(hit_line) == 0, "the timing scenario touched a line "
                                         "it did not name");
}

// ===========================================================================
// (o) A randomized soak under a storming bus
// ===========================================================================
TEST_CASE("LsuCluster: a long mixed soak stays byte-exact",
          "[rtl][lsu_cluster]") {
    // STORM slave: waitrequest, inter-beat gaps and latency jitter, so the
    // master's hold obligations and the cache's own retry paths are live for
    // the whole run.
    Bench b(0x15'0013u, 25, 20, 6);
    b.wb_accept_delay_ = 6;
    b.gap_pct_ = 15;

    // A pool small enough that its lines alias sets and evict each other, and
    // an operation mix that reaches every shape the directed cases isolate.
    std::mt19937 rng(0x5EED'15C0u);
    constexpr int kOps = 400;
    for (int i = 0; i < kOps; i++) {
        const uint32_t w = rng() % kWarps;
        const int size = static_cast<int>(rng() % 3u);
        const bool is_store = (rng() % 100u) < 40u;
        const uint32_t pick = rng() % 100u;
        const uint32_t base_line = kBaseLine + 0x1000u
                                   + static_cast<uint32_t>(rng() % 20u) * 0x81u;

        std::array<uint32_t, kLanes> a{};
        if (pick < 45u) {
            a = addr_coalesced(base_line, size, static_cast<int>(rng() % 32u));
        } else if (pick < 70u) {
            const int per_group = 1 << (rng() % 4u);   // 1, 2, 4 or 8
            a = addr_partial(base_line, 1u + (rng() % 5u), per_group, size);
        } else if (pick < 85u) {
            a = addr_scattered(base_line, 1u + (rng() % 3u), size);
        } else {
            // Two lines' worth of lanes with heavy byte collisions inside each,
            // so the collision case and the grouping are exercised together.
            for (int l = 0; l < kLanes; l++) {
                const uint32_t line = base_line + static_cast<uint32_t>(l & 1);
                a[static_cast<size_t>(l)] = align_down(
                    line * kLineBytes + static_cast<uint32_t>((l & 7) * 4), size);
            }
        }
        uint32_t mask = rng();
        if ((rng() % 20u) == 0u) mask = 0u;                       // fully inactive
        else if ((rng() % 12u) == 0u) mask = 1u << (rng() % 32u); // single lane
        const uint32_t dest = ((rng() % 10u) == 0u) ? 0u : (1u + rng() % 30u);
        Op op = mk_op(is_store, w, dest, size, (rng() & 1u) != 0u, mask, a,
                      rng(), is_store ? "a swept store" : "a swept load");
        // §5.2's same-byte rule is a SOFTWARE contract, so the soak honors it:
        // where the address shape above puts several lanes on one byte, those
        // lanes are made to agree, which keeps the collision coverage (the
        // grouping and the merge still see it) while leaving every byte defined
        // and every comparison in this bench exact. Deliberate disagreement is
        // the directed case (f)'s business alone.
        if (is_store) op = make_lanes_agree(op);
        b.push(op);
    }
    b.settle_and_compare("the mixed soak", 400000);

    LSU_CHECK(b.accepts_ == static_cast<uint64_t>(kOps),
              "the soak accepted " << b.accepts_ << " of " << kOps
              << " operations");
    LSU_CHECK(b.undef_bytes_ == 0u,
              "the soak generated " << b.undef_bytes_ << " differing-value "
              "same-byte collisions, so it violated the §5.2 software contract "
              "and masked that many bytes out of its own comparisons");
    // Coverage floors: the soak has to have actually reached the shapes it was
    // built for, or it proved nothing about them.
    LSU_CHECK(b.reads() >= 100,
              "the soak produced only " << b.reads() << " fetches");
    LSU_CHECK(b.writes() >= 50,
              "the soak produced only " << b.writes() << " write bursts");
    LSU_CHECK(b.wb_count_ >= 100,
              "the soak produced only " << b.wb_count_ << " writeback packets");
    LSU_CHECK(b.max_fifo_ == kFifoEntries,
              "the decoupling FIFO peaked at " << b.max_fifo_ << " of its "
              << kFifoEntries << " entries, so the soak never filled it");
    for (uint32_t w = 0; w < kWarps; w++) {
        LSU_CHECK(b.wb_by_warp_[w] > 0,
                  "warp " << w << " produced no writeback packet over the "
                  "soak, so its buffer was never exercised");
    }
    // The geometry's observable consequence, and the reason this bench
    // attributes a packet by destination rather than by queue position: with
    // ENTRIES buffers per warp a later load retires ahead of an earlier one
    // whenever the earlier one missed (§5.2.1 retains ordering only within an
    // entry). A soak that never reordered would mean the entry set was never
    // more than one deep, and the retarget would be untested.
    LSU_CHECK(b.wb_out_of_order_ > 0,
              "the soak never retired a warp's load ahead of an older one, so "
              "the multi-entry gather file behaved as a single buffer "
              "throughout");
}

TEST_CASE("LsuCluster: assertion count", "[rtl][lsu_cluster]") {
    std::cout << "[tb_lsu_cluster] Catch2 assertions executed: " << g_checks
              << std::endl;
    REQUIRE(g_checks > 0);
}
