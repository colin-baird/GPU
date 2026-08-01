// Scenario suite for smem_unit, shared by the real TB and the L1 mutation
// gate's driver (the two differ only in which Verilated model they name).
//
// WHAT THE REFERENCE IS. Everything here is written from spec §5.7 and from the
// timing model's own semantics — never from the RTL. Two independent pieces
// carry it:
//
//   * smem_conflict_drain_model.h (reused verbatim from the drain cell's suite)
//     restates the bank-conflict election, and therefore the DEGREE d, twice
//     over: an operational residual-mask loop and a declarative
//     max-distinct-words-per-bank count that shares no code with it.
//   * `Model` below restates the unit as spec §5.7's OCCUPANCY charged through
//     a COUNTDOWN — `cycles_remaining = shared_mem_bram_latency_cycles + d`,
//     decremented once per cycle, exactly the shape
//     `SharedMemoryUnit::evaluate()` uses, with the sim's `Reg` seed/commit
//     discipline reproduced by computing every expectation from committed state
//     before applying the cycle's edge. The RTL reaches the same schedule
//     through a residual mask and a capture stage, so the two are structurally
//     different statements of one contract: a shared off-by-one in the drain
//     shape cannot be mirrored by the thing checking it.
//
// THE SCHEDULE THE MODEL ENCODES, for a pop at cycle t and degree d:
//   busy across t+1 .. t+d+1 (that is the spec's 1 + d occupancy, and it is
//   what the two port-busy predicates are functions of); a SHLD with dest != 0
//   first presenting wb_valid at t+d+2 and holding it until the cycle wb_take
//   fires; a SHST or an x0-destined SHLD freeing the port at t+d+1 with no
//   writeback ever. The successor pops on the first cycle busy is low.
//
// WHAT EVERY CYCLE CHECKS. `Harness::step()` compares EVERY output of the DUT
// against the model on EVERY cycle before advancing, so a schedule that is one
// cycle early or late anywhere fails at the first divergent cycle rather than
// at whatever the scenario happened to sample. The directed scenarios then
// additionally pin ABSOLUTE cycle numbers computed by hand from the spec, which
// is what would catch the model itself being wrong.
//
// READ-DURING-WRITE IS NEVER VALUED. spec §5.7 grants no ordering between a
// store (SIMT or engine) and a concurrent read (SIMT or stream), and
// prim_ram_sdp's artifact-4 semantics make the word UNDEFINED when a bank's
// read and write hit the same row in one cycle. The model therefore tracks a
// per-bank / per-lane KNOWN flag and the harness skips the comparison wherever
// the corner was reached — asserting an incidental answer there would turn a
// documented non-promise into a test the RTL must keep. What is still checked
// across that corner is that the write landed.
//
// The harness refuses to drive an illegal stimulus (a push while full, a take
// while invalid, an acquire while the matching port is busy, an engine write
// outside its grant, a zero active mask): those are the unit's unguarded input
// contracts, and a suite that violated them would be measuring undefined
// behavior.
#pragma once

#include "catch.hpp"

#include "smem_conflict_drain_model.h"

#include <array>
#include <cstdint>
#include <deque>
#include <string>
#include <vector>

namespace smem_unit_tb {

// ---------------------------------------------------------------------------
// Geometry, restated from spec §5.7 / smem_pkg.sv rather than read from the DUT
// ---------------------------------------------------------------------------
constexpr int kLanes = 32;          // WARP_SIZE
constexpr int kBanks = 32;          // shared_mem_banks
constexpr int kRows = 256;          // shared_mem_size_words / banks
constexpr int kRowW = 8;
constexpr uint32_t kSizeWords = 8192;      // shared_mem_size_words
constexpr uint32_t kOobBytes = kSizeWords * 4u;
constexpr int kFifoDepth = 4;       // shared_mem_fifo_depth
constexpr int kBramLatency = 1;     // shared_mem_bram_latency_cycles
constexpr uint32_t kWordMask = smem_drain_model::kWordMask;   // 30 bits

// The row field of a scratchpad byte address: one bank row spans BANKS words,
// i.e. 128 bytes, so the row is addr[14:7].
constexpr int kRowLsb = 7;

// smem_fifo_entry_t is a packed struct, so its FIRST member occupies the most
// significant bits. Laid out from the least significant end that is:
//   st_data     [1023:0]     lane i at word i
//   lane_addr   [2047:1024]  lane i at word 32 + i
//   active_mask [2079:2048]  word 64
//   is_load     [2080]       word 65 bit 0
//   dest        [2085:2081]  word 65 bits 5:1
//   warp        [2088:2086]  word 65 bits 8:6
constexpr int kEntryWords = 66;     // ceil(2089 / 32)

// A Catch2 failure that costs nothing on the passing path: the message is only
// built inside the branch that fails. The sweeps run this millions of times.
#define SMEM_CHECK(cond, msg)          \
    do {                               \
        if (!(cond)) {                 \
            FAIL(msg);                 \
        }                              \
    } while (0)

inline std::string hex(uint32_t value) {
    static const char* digits = "0123456789abcdef";
    std::string out = "0x";
    for (int shift = 28; shift >= 0; shift -= 4) {
        out.push_back(digits[(value >> shift) & 0xFu]);
    }
    return out;
}

// Cheap deterministic PRNG so the TB has no <random> version dependence. The
// bare LCG state is finalized through an xorshift-multiply before it is
// returned: an LCG's low bits have a period as short as 2, so a caller taking
// `value & 1` or `value % 8` off the raw state gets a fixed cycle rather than a
// choice -- and a stimulus generator that picks its access type that way stops
// generating one of them.
inline uint32_t next_rand(uint32_t& state) {
    state = state * 1664525u + 1013904223u;
    uint32_t x = state;
    x ^= x >> 16;
    x *= 2246822519u;
    x ^= x >> 13;
    return x;
}

// Address-keyed data generator: a word's contents are a pure function of its
// index and a seed, so a mirror mismatch names the word that is wrong rather
// than "some value differs". (The shape replay_support.h's generated_byte()
// uses, restated here so this TB stays self-contained.)
inline uint32_t generated_word(uint32_t seed, uint32_t word_index) {
    uint32_t x = word_index * 2654435761u + seed;
    x ^= x >> 15;
    x *= 2246822519u;
    x ^= x >> 13;
    x *= 3266489917u;
    x ^= x >> 16;
    return x;
}

inline uint32_t bank_of_word(uint32_t word) { return word & (kBanks - 1u); }
inline uint32_t row_of_word(uint32_t word) { return (word >> 5) & 0xFFu; }
inline bool word_in_range(uint32_t word) { return word < kSizeWords; }

// ---------------------------------------------------------------------------
// One queued warp access (one smem_fifo_entry_t)
// ---------------------------------------------------------------------------
struct Access {
    bool is_load = true;
    uint32_t warp = 0;
    uint32_t dest = 1;
    uint32_t active_mask = 0xFFFFFFFFu;
    std::array<uint32_t, kLanes> addr{};      // full 32-bit BYTE addresses
    std::array<uint32_t, kLanes> st_data{};

    // spec §5.7's low-two-bit masking, made structural: a lane's word index is
    // its address bits [31:2], so a misaligned address maps to its containing
    // word with no fault.
    uint32_t word(int lane) const { return (addr[lane] >> 2) & kWordMask; }

    smem_drain_model::LaneWords words() const {
        smem_drain_model::LaneWords w{};
        for (int i = 0; i < kLanes; i++) w[i] = word(i);
        return w;
    }
};

inline void pack_entry(const Access& a, uint32_t* w) {
    for (int i = 0; i < kLanes; i++) w[i] = a.st_data[i];
    for (int i = 0; i < kLanes; i++) w[kLanes + i] = a.addr[i];
    for (int i = kLanes * 2 + 2; i < kEntryWords; i++) w[i] = 0;
    w[64] = a.active_mask;
    w[65] = (a.is_load ? 1u : 0u) | ((a.dest & 0x1Fu) << 1) |
            ((a.warp & 0x7u) << 6);
}

// ---------------------------------------------------------------------------
// The cycle's stimulus on all four edges
// ---------------------------------------------------------------------------
struct Inputs {
    bool push = false;
    Access entry{};

    bool wb_take = false;

    bool strm_rd_en = false;
    uint32_t strm_rd_addr = 0;       // byte address; only [14:7] is the row
    bool strm_owned = false;
    bool strm_acquire = false;

    bool eng_wr_en = false;
    uint32_t eng_wr_addr = 0;        // byte base of one bank-row group
    uint32_t eng_wr_mask = 0;
    std::array<uint32_t, kBanks> eng_wr_data{};
    bool eng_owned = false;
    bool eng_acquire = false;
};

// ---------------------------------------------------------------------------
// The reference: spec §5.7's occupancy as a countdown, plus a mirror scratchpad
// ---------------------------------------------------------------------------
struct Model {
    // Storage. prim_ram_sdp powers up all-zero (wrapper artifact 4), so the
    // mirror and the registered read bus both start at zero.
    std::vector<uint32_t> mem = std::vector<uint32_t>(kSizeWords, 0u);
    std::array<uint32_t, kBanks> bank_rd{};
    std::array<bool, kBanks> bank_rd_known{};

    // The decoupling FIFO, as a plain queue: fifo_reg's head is REGISTERED, so
    // the queue's state entering a cycle IS what head_valid_q / head_data_q
    // present during it.
    std::deque<Access> q;

    // The single in-flight access.
    bool busy = false;
    int countdown = 0;
    Access pend{};
    std::vector<smem_drain_model::Step> steps;
    int step_idx = 0;

    // The loser-holds writeback buffer.
    bool res_valid = false;
    std::array<uint32_t, kLanes> res{};
    std::array<bool, kLanes> res_known{};
    uint32_t res_warp = 0;
    uint32_t res_dest = 0;

    // Gather in progress for the in-flight load.
    std::array<uint32_t, kLanes> gather{};
    std::array<bool, kLanes> gather_known{};

    // Bookkeeping the scenarios read.
    uint64_t pops = 0;
    uint64_t drains_done = 0;
    uint64_t x0_drops = 0;
    uint64_t retires = 0;
    // Cycles where some bank saw a read and a write at the SAME row: the
    // undefined-read corner, counted so a suite can prove it reached it without
    // ever valuing what came back.
    uint64_t rdw_corners = 0;
    int64_t last_pop_cycle = -1;
    int64_t last_degree = 0;

    Model() {
        bank_rd.fill(0u);
        bank_rd_known.fill(true);
        gather.fill(0u);
        gather_known.fill(true);
        res.fill(0u);
        res_known.fill(true);
    }

    // ---- the committed-state outputs -------------------------------------
    bool fifo_full() const { return q.size() >= static_cast<size_t>(kFifoDepth); }
    uint32_t fifo_size() const { return static_cast<uint32_t>(q.size()); }
    bool head_valid() const { return !q.empty(); }
    bool strm_port_busy() const { return busy && pend.is_load; }
    bool eng_wr_port_busy() const { return busy && !pend.is_load; }
    // spec §5.7's BARRIER-release visibility predicate, deliberately
    // conservative: any queued entry counts as not-quiescent, because the
    // in-order FIFO can hide a store behind a blocked load head.
    bool quiescent() const { return !head_valid() && !eng_wr_port_busy(); }

    bool drain_step_active() const {
        return busy && step_idx < static_cast<int>(steps.size());
    }

    // The degree an access is charged, from the drain model's iterative loop.
    static uint32_t degree_of(const Access& a) {
        return smem_drain_model::iterative_degree(a.active_mask, a.words());
    }

    // Would a head of this type be blocked this cycle? spec §5.7: the streamer
    // owns the read ports (so a SHLD waits), the engine owns the write ports
    // (so a SHST waits), each committed grant ORed with its combinational
    // acquire wire.
    static bool head_blocked(bool is_load, const Inputs& in) {
        return is_load ? (in.strm_owned || in.strm_acquire)
                       : (in.eng_owned || in.eng_acquire);
    }

    bool would_pop(const Inputs& in) const {
        return !busy && head_valid() && !head_blocked(q.front().is_load, in);
    }

    // ---- one clock edge ---------------------------------------------------
    void commit(const Inputs& in, int64_t cycle) {
        const bool step_active = drain_step_active();
        const smem_drain_model::Step* st =
            step_active ? &steps[static_cast<size_t>(step_idx)] : nullptr;

        // ---- bank read port ------------------------------------------------
        uint32_t rd_en = 0;
        std::array<uint32_t, kBanks> rd_row{};
        rd_row.fill(0u);
        if (in.strm_rd_en) {
            rd_en = 0xFFFFFFFFu;
            rd_row.fill((in.strm_rd_addr >> kRowLsb) & 0xFFu);
        } else if (st != nullptr && pend.is_load) {
            for (int b = 0; b < kBanks; b++) {
                if (((st->bank_sel >> b) & 1u) == 0u) continue;
                if (!word_in_range(st->bank_word[b])) continue;   // no-fault path
                rd_en |= 1u << b;
                rd_row[b] = st->bank_row[b];
            }
        }

        // ---- bank write port ----------------------------------------------
        uint32_t wr_en = 0;
        std::array<uint32_t, kBanks> wr_row{};
        std::array<uint32_t, kBanks> wr_data{};
        wr_row.fill(0u);
        wr_data.fill(0u);
        if (in.eng_wr_en) {
            wr_en = in.eng_wr_mask;
            const uint32_t row = (in.eng_wr_addr >> kRowLsb) & 0xFFu;
            for (int b = 0; b < kBanks; b++) {
                wr_row[b] = row;
                wr_data[b] = in.eng_wr_data[static_cast<size_t>(b)];
            }
        } else if (st != nullptr && !pend.is_load) {
            for (int b = 0; b < kBanks; b++) {
                if (((st->bank_sel >> b) & 1u) == 0u) continue;
                if (!word_in_range(st->bank_word[b])) continue;   // dropped
                wr_en |= 1u << b;
                wr_row[b] = st->bank_row[b];
                // Every lane merged onto a bank shares its word, so they all
                // address one location and only their data differs. The
                // functional model applies a warp's stores in ASCENDING lane
                // order, so the last write standing is the HIGHEST-indexed
                // merged lane's.
                for (int i = 0; i < kLanes; i++) {
                    if (((st->serve >> i) & 1u) == 0u) continue;
                    if (static_cast<int>(bank_of_word(pend.word(i))) != b) continue;
                    wr_data[b] = pend.st_data[static_cast<size_t>(i)];
                }
            }
        }

        // ---- the load's per-lane capture, valued at the READ edge ----------
        if (st != nullptr && pend.is_load) {
            for (int i = 0; i < kLanes; i++) {
                if (((st->serve >> i) & 1u) == 0u) continue;
                const uint32_t w = pend.word(i);
                if (!word_in_range(w)) {
                    gather[static_cast<size_t>(i)] = 0u;       // reads return 0
                    gather_known[static_cast<size_t>(i)] = true;
                    continue;
                }
                const int b = static_cast<int>(bank_of_word(w));
                const bool collide = (((wr_en >> b) & 1u) != 0u) &&
                                     (wr_row[b] == rd_row[b]);
                gather[static_cast<size_t>(i)] = mem[w];
                gather_known[static_cast<size_t>(i)] = !collide;
            }
        }

        // ---- the registered read bus --------------------------------------
        for (int b = 0; b < kBanks; b++) {
            if ((((rd_en & wr_en) >> b) & 1u) != 0u && rd_row[b] == wr_row[b]) {
                rdw_corners++;
                break;
            }
        }
        for (int b = 0; b < kBanks; b++) {
            if (((rd_en >> b) & 1u) == 0u) continue;   // no accepted read: holds
            const uint32_t w = rd_row[b] * kBanks + static_cast<uint32_t>(b);
            const bool collide = (((wr_en >> b) & 1u) != 0u) &&
                                 (wr_row[b] == rd_row[b]);
            bank_rd[static_cast<size_t>(b)] = mem[w];
            bank_rd_known[static_cast<size_t>(b)] = !collide;
        }

        // ---- writes land ---------------------------------------------------
        for (int b = 0; b < kBanks; b++) {
            if (((wr_en >> b) & 1u) == 0u) continue;
            mem[wr_row[b] * kBanks + static_cast<uint32_t>(b)] = wr_data[b];
        }

        // ---- the occupancy countdown ---------------------------------------
        if (busy) {
            if (res_valid && in.wb_take) {
                res_valid = false;
                busy = false;
                retires++;
            } else if (countdown > 0) {
                countdown--;
                if (countdown == 0 && !res_valid) {
                    drains_done++;
                    if (pend.is_load && pend.dest != 0u) {
                        res_valid = true;
                        res = gather;
                        res_known = gather_known;
                        res_warp = pend.warp;
                        res_dest = pend.dest;
                    } else {
                        busy = false;
                        retires++;
                        if (pend.is_load) x0_drops++;
                    }
                }
            }
        } else if (head_valid() && !head_blocked(q.front().is_load, in)) {
            pend = q.front();
            q.pop_front();
            busy = true;
            steps = smem_drain_model::drain(pend.active_mask, pend.words());
            step_idx = 0;
            countdown = kBramLatency + static_cast<int>(steps.size());
            gather.fill(0u);          // the pop clears all 32 result slots
            gather_known.fill(true);
            pops++;
            last_pop_cycle = cycle;
            last_degree = static_cast<int64_t>(steps.size());
        }

        if (st != nullptr) step_idx++;
        if (in.push) q.push_back(in.entry);
    }
};

// ---------------------------------------------------------------------------
// Reachability bookkeeping: a soak that never produced a broadcast, a conflict,
// an out-of-range lane, a withheld result or a concurrent port would pass
// everything below and mean nothing.
// ---------------------------------------------------------------------------
struct Coverage {
    uint64_t accesses = 0;
    uint64_t loads = 0;
    uint64_t stores = 0;
    uint64_t x0_loads = 0;
    uint64_t broadcasts = 0;         // a step retiring more lanes than banks used
    uint64_t conflicts = 0;          // an access of degree > 1
    uint64_t worst_case = 0;         // an access of degree == 32
    uint64_t oob_lanes = 0;
    uint64_t misaligned_lanes = 0;
    uint64_t wb_holds = 0;           // a result withheld for at least one cycle
    uint64_t strm_reads = 0;
    uint64_t eng_writes = 0;
    uint64_t store_during_stream = 0;   // SHST drain concurrent with a stream read
    uint64_t load_during_eng_write = 0; // SHLD drain concurrent with an engine write
    uint64_t blocked_load_pops = 0;
    uint64_t blocked_store_pops = 0;
    uint64_t acquire_races = 0;       // an acquire on the very cycle a pop was due
    uint64_t fifo_full_cycles = 0;
    uint64_t rdw_corners = 0;         // a same bank+row read and write in one cycle
};

// ---------------------------------------------------------------------------
// The harness: drives one cycle, checks every output against the model first
// ---------------------------------------------------------------------------
template <typename Dut>
class Harness {
public:
    explicit Harness(Dut& dut) : dut_(dut) { reset(); }

    Model& model() { return m_; }
    const Model& model() const { return m_; }
    int64_t cycle() const { return cycle_; }
    Coverage cov{};

    void reset() {
        idle_inputs();
        dut_.rst_n = 0;
        dut_.clk = 0;
        dut_.eval();
        for (int i = 0; i < 3; i++) tick();
        dut_.rst_n = 1;
        dut_.eval();
        m_ = Model();
        cycle_ = 0;
    }

    // Post-reset idle: every output reads its documented reset value. Sampled
    // before any stimulus, so it is the power-up state and not an incidental
    // one. wb_warp/dest/data are deliberately NOT sampled — they are qualified
    // by wb_valid_q, and reading them unqualified would manufacture a
    // difference between the two --x-assign builds that the module never
    // promised to avoid.
    void check_reset_state() {
        SMEM_CHECK(dut_.fifo_full_q == 0, "reset: fifo_full_q set");
        SMEM_CHECK(dut_.fifo_size_q == 0, "reset: fifo_size_q non-zero");
        SMEM_CHECK(dut_.wb_valid_q == 0, "reset: wb_valid_q set");
        SMEM_CHECK(dut_.strm_port_busy_q == 0, "reset: strm_port_busy_q set");
        SMEM_CHECK(dut_.eng_wr_port_busy_q == 0, "reset: eng_wr_port_busy_q set");
        SMEM_CHECK(dut_.store_path_quiescent_q == 1,
                   "reset: store_path_quiescent_q clear");
    }

    // A cycle is split so a scenario can read the outputs DURING it: present()
    // drives and checks, advance() takes the edge. step() is both.
    void present(const Inputs& in) {
        guard_legal(in);
        drive(in);
        dut_.eval();
        compare(in);
        note_coverage(in);
    }

    void advance(const Inputs& in) {
        tick();
        m_.commit(in, cycle_);
        cycle_++;
    }

    void step(const Inputs& in) {
        present(in);
        advance(in);
    }

    void idle(int cycles) {
        Inputs in;
        for (int i = 0; i < cycles; i++) step(in);
    }

    // Runs idle cycles until `pred` holds against the model, failing rather
    // than hanging if the DUT never gets there.
    template <typename Pred>
    void idle_until(Pred pred, int max_cycles, const char* what) {
        for (int i = 0; i < max_cycles; i++) {
            if (pred(m_)) return;
            idle(1);
        }
        SMEM_CHECK(false, "timed out after " << max_cycles
                          << " cycles waiting for " << what);
    }

    // ---- observation helpers used by the directed scenarios ---------------
    bool dut_strm_port_busy() const { return dut_.strm_port_busy_q != 0; }
    bool dut_eng_port_busy() const { return dut_.eng_wr_port_busy_q != 0; }
    bool dut_unit_busy() const {
        return dut_.strm_port_busy_q != 0 || dut_.eng_wr_port_busy_q != 0;
    }
    bool dut_wb_valid() const { return dut_.wb_valid_q != 0; }
    bool dut_quiescent() const { return dut_.store_path_quiescent_q != 0; }
    bool dut_fifo_full() const { return dut_.fifo_full_q != 0; }
    uint32_t dut_fifo_size() const { return static_cast<uint32_t>(dut_.fifo_size_q); }
    uint32_t dut_wb_lane(int lane) const {
        return static_cast<uint32_t>(dut_.wb_data_q[lane]);
    }
    uint32_t dut_strm_lane(int bank) const {
        return static_cast<uint32_t>(dut_.strm_rd_data_q[bank]);
    }

    // Every committed-state output, snapshotted for the combinational-path
    // check below.
    struct Snapshot {
        uint32_t full, size, wb_valid, wb_warp, wb_dest;
        uint32_t strm_busy, eng_busy, quiescent;
        std::array<uint32_t, kLanes> wb_data{};
        std::array<uint32_t, kBanks> strm_data{};
    };

    Snapshot snapshot() const {
        Snapshot s;
        s.full = dut_.fifo_full_q;
        s.size = dut_.fifo_size_q;
        s.wb_valid = dut_.wb_valid_q;
        s.wb_warp = dut_.wb_warp_q;
        s.wb_dest = dut_.wb_dest_q;
        s.strm_busy = dut_.strm_port_busy_q;
        s.eng_busy = dut_.eng_wr_port_busy_q;
        s.quiescent = dut_.store_path_quiescent_q;
        for (int i = 0; i < kLanes; i++) s.wb_data[i] = dut_.wb_data_q[i];
        for (int b = 0; b < kBanks; b++) s.strm_data[b] = dut_.strm_rd_data_q[b];
        return s;
    }

    // Provoke every input mid-cycle and require nothing committed moves: the
    // three port predicates and the writeback lines are documented as
    // zero-logic functions of committed registers with NO combinational path
    // from any input. This is the only check that can see such a path; a cycle
    // -level comparison cannot, because a registered copy of the same function
    // agrees on every cycle but one.
    void check_no_combinational_path(const Inputs& base) {
        drive(base);
        dut_.eval();
        const Snapshot want = snapshot();
        for (uint32_t pattern = 0; pattern < 128u; pattern++) {
            Inputs probe = base;
            probe.strm_owned = ((pattern >> 0) & 1u) != 0u;
            probe.strm_acquire = ((pattern >> 1) & 1u) != 0u;
            probe.eng_owned = ((pattern >> 2) & 1u) != 0u;
            probe.eng_acquire = ((pattern >> 3) & 1u) != 0u;
            probe.push = ((pattern >> 4) & 1u) != 0u && !m_.fifo_full();
            // The two address-port enables and the take are probed too: no
            // clock edge is taken here, so this is a pure combinational
            // question and none of the input contracts is engaged.
            probe.strm_rd_en = ((pattern >> 5) & 1u) != 0u;
            probe.eng_wr_en = ((pattern >> 6) & 1u) != 0u;
            probe.wb_take = ((pattern >> 5) & 1u) != 0u;
            drive(probe);
            dut_.eval();
            const Snapshot got = snapshot();
            SMEM_CHECK(same(want, got),
                       "cycle " << cycle_ << ": a committed output moved when "
                       "input pattern " << pattern << " was provoked mid-cycle");
        }
        drive(base);
        dut_.eval();
    }

private:
    Dut& dut_;
    Model m_;
    int64_t cycle_ = 0;

    static bool same(const Snapshot& a, const Snapshot& b) {
        if (a.full != b.full || a.size != b.size || a.wb_valid != b.wb_valid ||
            a.strm_busy != b.strm_busy || a.eng_busy != b.eng_busy ||
            a.quiescent != b.quiescent) {
            return false;
        }
        // warp/dest/data only carry a claim while wb_valid_q is set.
        if (a.wb_valid != 0u) {
            if (a.wb_warp != b.wb_warp || a.wb_dest != b.wb_dest) return false;
            for (int i = 0; i < kLanes; i++) {
                if (a.wb_data[i] != b.wb_data[i]) return false;
            }
        }
        for (int b2 = 0; b2 < kBanks; b2++) {
            if (a.strm_data[b2] != b.strm_data[b2]) return false;
        }
        return true;
    }

    void idle_inputs() {
        dut_.fifo_push = 0;
        for (int i = 0; i < kEntryWords; i++) dut_.fifo_entry[i] = 0;
        dut_.wb_take = 0;
        dut_.strm_rd_en = 0;
        dut_.strm_rd_addr = 0;
        dut_.strm_owned_q = 0;
        dut_.strm_acquire = 0;
        dut_.eng_wr_en = 0;
        dut_.eng_wr_addr = 0;
        dut_.eng_wr_mask = 0;
        for (int b = 0; b < kBanks; b++) dut_.eng_wr_data[b] = 0;
        dut_.eng_owned_q = 0;
        dut_.eng_acquire = 0;
    }

    void drive(const Inputs& in) {
        dut_.fifo_push = in.push ? 1 : 0;
        uint32_t entry[kEntryWords];
        pack_entry(in.entry, entry);
        for (int i = 0; i < kEntryWords; i++) dut_.fifo_entry[i] = entry[i];
        dut_.wb_take = in.wb_take ? 1 : 0;
        dut_.strm_rd_en = in.strm_rd_en ? 1 : 0;
        dut_.strm_rd_addr = in.strm_rd_addr & 0x7FFFu;
        dut_.strm_owned_q = in.strm_owned ? 1 : 0;
        dut_.strm_acquire = in.strm_acquire ? 1 : 0;
        dut_.eng_wr_en = in.eng_wr_en ? 1 : 0;
        dut_.eng_wr_addr = in.eng_wr_addr & 0x7FFFu;
        dut_.eng_wr_mask = in.eng_wr_mask;
        for (int b = 0; b < kBanks; b++) {
            dut_.eng_wr_data[b] = in.eng_wr_data[static_cast<size_t>(b)];
        }
        dut_.eng_owned_q = in.eng_owned ? 1 : 0;
        dut_.eng_acquire = in.eng_acquire ? 1 : 0;
    }

    void tick() {
        dut_.clk = 0;
        dut_.eval();
        dut_.clk = 1;
        dut_.eval();
    }

    // The unit's unguarded input contracts, enforced on the stimulus rather
    // than on the DUT: driving outside them measures undefined behavior.
    void guard_legal(const Inputs& in) {
        SMEM_CHECK(!(in.push && m_.fifo_full()),
                   "cycle " << cycle_ << ": stimulus pushed while full");
        SMEM_CHECK(!(in.push && in.entry.active_mask == 0u),
                   "cycle " << cycle_ << ": stimulus pushed a zero active mask");
        SMEM_CHECK(!(in.wb_take && !m_.res_valid),
                   "cycle " << cycle_ << ": stimulus took an absent result");
        SMEM_CHECK(!(in.strm_acquire && m_.strm_port_busy()),
                   "cycle " << cycle_ << ": stimulus acquired a busy read port");
        SMEM_CHECK(!(in.eng_acquire && m_.eng_wr_port_busy()),
                   "cycle " << cycle_ << ": stimulus acquired a busy write port");
        SMEM_CHECK(!(in.eng_wr_en && !in.eng_owned),
                   "cycle " << cycle_ << ": stimulus wrote outside the engine grant");
        SMEM_CHECK(!(in.strm_rd_en && !in.strm_owned),
                   "cycle " << cycle_ << ": stimulus read outside the stream grant");
        // The two bank port muxes are 2:1 selects whose sources are exclusive
        // BY PROTOCOL. A stimulus that made them coexist would be testing the
        // mux's arbitrary priority instead of the unit.
        SMEM_CHECK(!(in.strm_rd_en && m_.drain_step_active() && m_.pend.is_load),
                   "cycle " << cycle_ << ": stimulus read while a SHLD drained");
        SMEM_CHECK(!(in.eng_wr_en && m_.drain_step_active() && !m_.pend.is_load),
                   "cycle " << cycle_ << ": stimulus wrote while a SHST drained");
    }

    void compare(const Inputs& in) {
        (void)in;
        SMEM_CHECK((dut_.fifo_full_q != 0) == m_.fifo_full(),
                   "cycle " << cycle_ << ": fifo_full_q " << (dut_.fifo_full_q != 0)
                   << " != " << m_.fifo_full());
        SMEM_CHECK(static_cast<uint32_t>(dut_.fifo_size_q) == m_.fifo_size(),
                   "cycle " << cycle_ << ": fifo_size_q "
                   << static_cast<uint32_t>(dut_.fifo_size_q) << " != "
                   << m_.fifo_size());
        SMEM_CHECK((dut_.strm_port_busy_q != 0) == m_.strm_port_busy(),
                   "cycle " << cycle_ << ": strm_port_busy_q "
                   << (dut_.strm_port_busy_q != 0) << " != " << m_.strm_port_busy());
        SMEM_CHECK((dut_.eng_wr_port_busy_q != 0) == m_.eng_wr_port_busy(),
                   "cycle " << cycle_ << ": eng_wr_port_busy_q "
                   << (dut_.eng_wr_port_busy_q != 0) << " != "
                   << m_.eng_wr_port_busy());
        SMEM_CHECK((dut_.store_path_quiescent_q != 0) == m_.quiescent(),
                   "cycle " << cycle_ << ": store_path_quiescent_q "
                   << (dut_.store_path_quiescent_q != 0) << " != " << m_.quiescent());
        SMEM_CHECK((dut_.wb_valid_q != 0) == m_.res_valid,
                   "cycle " << cycle_ << ": wb_valid_q " << (dut_.wb_valid_q != 0)
                   << " != " << m_.res_valid);
        if (m_.res_valid) {
            SMEM_CHECK(static_cast<uint32_t>(dut_.wb_warp_q) == m_.res_warp,
                       "cycle " << cycle_ << ": wb_warp_q "
                       << static_cast<uint32_t>(dut_.wb_warp_q) << " != "
                       << m_.res_warp);
            SMEM_CHECK(static_cast<uint32_t>(dut_.wb_dest_q) == m_.res_dest,
                       "cycle " << cycle_ << ": wb_dest_q "
                       << static_cast<uint32_t>(dut_.wb_dest_q) << " != "
                       << m_.res_dest);
            for (int i = 0; i < kLanes; i++) {
                if (!m_.res_known[static_cast<size_t>(i)]) continue;
                const uint32_t got = static_cast<uint32_t>(dut_.wb_data_q[i]);
                SMEM_CHECK(got == m_.res[static_cast<size_t>(i)],
                           "cycle " << cycle_ << ": wb_data lane " << i << " "
                           << hex(got) << " != "
                           << hex(m_.res[static_cast<size_t>(i)]));
            }
        }
        for (int b = 0; b < kBanks; b++) {
            if (!m_.bank_rd_known[static_cast<size_t>(b)]) continue;
            const uint32_t got = static_cast<uint32_t>(dut_.strm_rd_data_q[b]);
            SMEM_CHECK(got == m_.bank_rd[static_cast<size_t>(b)],
                       "cycle " << cycle_ << ": strm_rd_data bank " << b << " "
                       << hex(got) << " != "
                       << hex(m_.bank_rd[static_cast<size_t>(b)]));
        }
    }

    void note_coverage(const Inputs& in) {
        if (m_.would_pop(in)) {
            const Access& a = m_.q.front();
            cov.accesses++;
            const uint32_t d = Model::degree_of(a);
            if (d > 1u) cov.conflicts++;
            if (d == 32u) cov.worst_case++;
            if (a.is_load) {
                cov.loads++;
                if (a.dest == 0u) cov.x0_loads++;
            } else {
                cov.stores++;
            }
            const auto steps = smem_drain_model::drain(a.active_mask, a.words());
            for (const auto& s : steps) {
                int lanes = 0;
                int banks = 0;
                for (int i = 0; i < kLanes; i++) if ((s.serve >> i) & 1u) lanes++;
                for (int b = 0; b < kBanks; b++) if ((s.bank_sel >> b) & 1u) banks++;
                if (lanes > banks) cov.broadcasts++;
            }
            for (int i = 0; i < kLanes; i++) {
                if (((a.active_mask >> i) & 1u) == 0u) continue;
                if (!word_in_range(a.word(i))) cov.oob_lanes++;
                if ((a.addr[static_cast<size_t>(i)] & 3u) != 0u) cov.misaligned_lanes++;
            }
        }
        if (m_.head_valid() && !m_.busy) {
            if (Model::head_blocked(m_.q.front().is_load, in)) {
                if (m_.q.front().is_load) cov.blocked_load_pops++;
                else cov.blocked_store_pops++;
                if ((m_.q.front().is_load && in.strm_acquire && !in.strm_owned) ||
                    (!m_.q.front().is_load && in.eng_acquire && !in.eng_owned)) {
                    cov.acquire_races++;
                }
            }
        }
        if (m_.res_valid && !in.wb_take) cov.wb_holds++;
        if (in.strm_rd_en) cov.strm_reads++;
        if (in.eng_wr_en) cov.eng_writes++;
        if (in.strm_rd_en && m_.drain_step_active() && !m_.pend.is_load) {
            cov.store_during_stream++;
        }
        if (in.eng_wr_en && m_.drain_step_active() && m_.pend.is_load) {
            cov.load_during_eng_write++;
        }
        if (m_.fifo_full()) cov.fifo_full_cycles++;
    }
};

// ---------------------------------------------------------------------------
// Access builders used by the directed scenarios
// ---------------------------------------------------------------------------

// A conflict-free stride-1 access: consecutive words fall in consecutive banks,
// so all 32 lanes retire in one step (spec §5.7's word/bank mapping).
inline Access stride1_access(bool is_load, uint32_t base_word, uint32_t dest,
                             uint32_t seed) {
    Access a;
    a.is_load = is_load;
    a.dest = dest;
    a.warp = 3;
    a.active_mask = 0xFFFFFFFFu;
    for (int i = 0; i < kLanes; i++) {
        const uint32_t w = base_word + static_cast<uint32_t>(i);
        a.addr[static_cast<size_t>(i)] = w << 2;
        a.st_data[static_cast<size_t>(i)] = generated_word(seed, w);
    }
    return a;
}

// An access of EXACTLY degree `d`: d lanes carrying d distinct words that all
// map to one bank, so the bank must serve them one per step. Lanes beyond d are
// inactive, which spec §2.6 excludes from the residual entirely.
inline Access degree_access(bool is_load, uint32_t d, uint32_t bank,
                            uint32_t dest, uint32_t seed) {
    Access a;
    a.is_load = is_load;
    a.dest = dest;
    a.warp = 1;
    a.active_mask = (d >= 32u) ? 0xFFFFFFFFu : ((1u << d) - 1u);
    for (int i = 0; i < kLanes; i++) {
        // Every lane maps to `bank`; the active ones carry distinct rows.
        const uint32_t row = static_cast<uint32_t>(i) % kRows;
        const uint32_t w = row * kBanks + bank;
        a.addr[static_cast<size_t>(i)] = w << 2;
        a.st_data[static_cast<size_t>(i)] = generated_word(seed, w);
    }
    return a;
}

// A random legal access across all the address regimes spec §5.7 distinguishes:
// conflict-free stride-1, full and partial broadcast, all-one-bank worst case,
// scattered in-range, full-30-bit (so out-of-range lanes appear), and
// misaligned addresses sprinkled through every one of them.
inline Access random_access(uint32_t& rng) {
    Access a;
    a.is_load = (next_rand(rng) & 1u) != 0u;
    a.warp = next_rand(rng) & 7u;
    a.dest = next_rand(rng) & 0x1Fu;          // x0 turns up about 1 access in 32
    uint32_t mask = next_rand(rng);
    if ((next_rand(rng) % 4u) == 0u) mask = 0xFFFFFFFFu;
    if (mask == 0u) mask = 1u;                // §2.6: an executing warp has lanes
    a.active_mask = mask;

    const uint32_t regime = next_rand(rng) % 7u;
    const uint32_t base = next_rand(rng) % kSizeWords;
    for (int i = 0; i < kLanes; i++) {
        uint32_t w;
        switch (regime) {
            case 0: w = (base + static_cast<uint32_t>(i)) % kSizeWords; break;
            case 1: w = base; break;
            case 2: w = (base + static_cast<uint32_t>(i) * kBanks) % kSizeWords;
                    break;
            case 3: w = next_rand(rng) % kSizeWords; break;
            case 4: w = next_rand(rng) & kWordMask; break;
            case 5: w = (base + static_cast<uint32_t>(i / 4)) % kSizeWords; break;
            default: w = (base + static_cast<uint32_t>(i) * 7u) % kSizeWords; break;
        }
        uint32_t addr = w << 2;
        if ((next_rand(rng) % 8u) == 0u) addr |= (next_rand(rng) & 3u);
        a.addr[static_cast<size_t>(i)] = addr;
        a.st_data[static_cast<size_t>(i)] = next_rand(rng);
    }
    return a;
}

// ===========================================================================
// Shared scenario steps
// ===========================================================================

// Fill a range of bank rows through the copy engine's write port, honoring the
// grant protocol. Used to give the scratchpad known contents before a load is
// checked against it.
template <typename Dut>
void seed_rows(Harness<Dut>& h, uint32_t seed, uint32_t row_lo, uint32_t row_hi) {
    Inputs acq;
    acq.eng_acquire = true;
    h.step(acq);
    for (uint32_t r = row_lo; r < row_hi; r++) {
        Inputs w;
        w.eng_owned = true;
        w.eng_wr_en = true;
        w.eng_wr_addr = r << kRowLsb;
        w.eng_wr_mask = 0xFFFFFFFFu;
        for (int b = 0; b < kBanks; b++) {
            w.eng_wr_data[static_cast<size_t>(b)] =
                generated_word(seed, r * kBanks + static_cast<uint32_t>(b));
        }
        h.step(w);
    }
    h.idle(1);   // grant released
}

// Run the unit down to fully idle: take any held result, let the queue drain.
template <typename Dut>
void quiesce(Harness<Dut>& h) {
    for (int i = 0; i < 4000; i++) {
        if (!h.model().busy && h.model().q.empty()) return;
        Inputs in;
        in.wb_take = h.model().res_valid;
        h.step(in);
    }
    SMEM_CHECK(false, "the unit never returned to idle");
}

// Walks one access's ENTIRE occupancy against ABSOLUTE cycle numbers derived by
// hand from spec §5.7 -- occupancy = shared_mem_bram_latency_cycles + d, the
// result first readable one cycle past the occupancy's end. The harness is
// already comparing every output every cycle against the countdown model; what
// this adds is the arithmetic, so a model that had the schedule wrong in the
// same way as the RTL would still be caught.
//
// Preconditions: the unit is idle with an empty queue. `hold_cycles` is how
// many extra cycles a load result is withheld from the arbiter before the take.
template <typename Dut>
void walk_single_access(Harness<Dut>& h, const Access& a, int hold_cycles) {
    const uint32_t d = Model::degree_of(a);
    const bool expects_wb = a.is_load && (a.dest != 0u);
    REQUIRE(!h.dut_unit_busy());
    REQUIRE(!h.dut_wb_valid());

    Inputs push_in;
    push_in.push = true;
    push_in.entry = a;
    const int64_t p = h.cycle();
    h.step(push_in);

    const Inputs idle;
    // t = p+1. fifo_reg's head is REGISTERED, so an entry pushed onto an empty
    // queue at p first shows at the head during p+1 -- the earliest cycle the
    // pop can fire. busy is still LOW during the pop cycle itself, which is
    // what leaves the same-cycle acquisition race for the acquire wires.
    const int64_t t = p + 1;
    h.present(idle);
    SMEM_CHECK(!h.dut_unit_busy(),
               "cycle " << t << ": a port read busy on the pop cycle itself");
    SMEM_CHECK(!h.dut_wb_valid(),
               "cycle " << t << ": a result before any drain step ran");
    h.advance(idle);

    for (uint32_t k = 1; k <= d + 1u; k++) {
        const int64_t c = t + static_cast<int64_t>(k);
        h.present(idle);
        SMEM_CHECK(h.dut_unit_busy(),
                   "cycle " << c << " (t+" << k << " of an occupancy of 1+"
                   << d << "): the port freed early");
        SMEM_CHECK(h.dut_strm_port_busy() == a.is_load,
                   "cycle " << c << ": strm_port_busy_q does not track "
                   "an in-flight LOAD");
        SMEM_CHECK(h.dut_eng_port_busy() == !a.is_load,
                   "cycle " << c << ": eng_wr_port_busy_q does not track "
                   "an in-flight STORE");
        SMEM_CHECK(!h.dut_wb_valid(),
                   "cycle " << c << " (t+" << k << ", d=" << d
                   << "): a result read high before t+d+2");
        h.advance(idle);
    }

    const int64_t done = t + static_cast<int64_t>(d) + 2;
    h.present(idle);
    if (expects_wb) {
        SMEM_CHECK(h.dut_wb_valid(),
                   "cycle " << done << ": no result at t+d+2 (d=" << d << ")");
        SMEM_CHECK(h.dut_strm_port_busy(),
                   "cycle " << done << ": the read port freed while the drained "
                   "result was still held");
    } else {
        SMEM_CHECK(!h.dut_unit_busy(),
                   "cycle " << done << ": still busy at t+d+2 (d=" << d
                   << ") -- an occupancy of 1+d ends at t+d+1");
        SMEM_CHECK(!h.dut_wb_valid(),
                   "cycle " << done << ": a store or an x0 load presented a "
                   "writeback");
    }
    h.advance(idle);

    if (!expects_wb) return;

    for (int i = 0; i < hold_cycles; i++) {
        h.present(idle);
        SMEM_CHECK(h.dut_wb_valid(),
                   "cycle " << h.cycle() << ": the result cleared with no take");
        SMEM_CHECK(h.dut_strm_port_busy(),
                   "cycle " << h.cycle() << ": the read port freed mid-hold");
        h.advance(idle);
    }

    Inputs take;
    take.wb_take = true;
    h.present(take);
    SMEM_CHECK(h.dut_wb_valid(), "the take cycle must still present the result");
    SMEM_CHECK(h.dut_strm_port_busy(),
               "the read port must stay busy through the take cycle itself");
    h.advance(take);

    h.present(idle);
    SMEM_CHECK(!h.dut_wb_valid(), "the result survived its own take");
    SMEM_CHECK(!h.dut_unit_busy(), "the take did not free the port");
    h.advance(idle);
}

// ===========================================================================
// Directed scenarios
// ===========================================================================

// Reset and power-up: every output at its documented idle value, and nothing
// moves while the unit is left alone.
template <typename Dut>
void scenario_reset_idle(Dut& dut) {
    Harness<Dut> h(dut);
    h.check_reset_state();
    for (int i = 0; i < 8; i++) {
        h.present(Inputs{});
        h.check_reset_state();
        h.advance(Inputs{});
    }
    // The banks power up all-zero (prim_ram_sdp artifact 4), so a stream read
    // of any row returns zeros -- the claim that makes the two --x-assign
    // builds agree on the read port.
    Inputs acq;
    acq.strm_acquire = true;
    h.step(acq);
    Inputs rd;
    rd.strm_owned = true;
    rd.strm_rd_en = true;
    rd.strm_rd_addr = 77u << kRowLsb;
    h.step(rd);
    Inputs own;
    own.strm_owned = true;
    h.present(own);
    for (int b = 0; b < kBanks; b++) {
        SMEM_CHECK(h.dut_strm_lane(b) == 0u,
                   "power-up read of bank " << b << " is not zero");
    }
    h.advance(own);
    REQUIRE(h.cycle() > 0);
}

// spec §5.7's occupancy for a STORE: 1 + d cycles of eng_wr_port_busy_q, no
// writeback ever, and the read port untouched throughout.
template <typename Dut>
void scenario_store_occupancy(Dut& dut) {
    Harness<Dut> h(dut);
    walk_single_access(h, stride1_access(false, 96u, 0u, 0x11u), 0);
    h.idle(2);
    walk_single_access(h, degree_access(false, 5u, 9u, 0u, 0x12u), 0);
    h.idle(2);
    walk_single_access(h, degree_access(false, 32u, 17u, 0u, 0x13u), 0);
    REQUIRE(h.model().drains_done == 3u);
    REQUIRE(h.model().x0_drops == 0u);
}

// spec §5.7's occupancy for a SHLD with dest != 0: the same 1 + d, then the
// result first readable at t+d+2 and held until the arbiter takes it.
template <typename Dut>
void scenario_load_schedule(Dut& dut) {
    Harness<Dut> h(dut);
    seed_rows(h, 0x2Cu, 0, 40);
    walk_single_access(h, stride1_access(true, 64u, 7u, 0u), 0);
    h.idle(2);
    walk_single_access(h, degree_access(true, 4u, 3u, 11u, 0u), 0);
    h.idle(2);
    walk_single_access(h, degree_access(true, 9u, 30u, 31u, 0u), 3);
    REQUIRE(h.model().retires == 3u);
}

// The occupancy formula at EVERY degree the drain can produce: 1..32 for both
// directions. A latency that were right at d=1 and wrong at d=32 -- or a drain
// that lost or gained a step at some width -- shows up here and nowhere else.
template <typename Dut>
void scenario_degree_sweep(Dut& dut) {
    Harness<Dut> h(dut);
    seed_rows(h, 0x5Du, 0, kRows);
    for (uint32_t d = 1; d <= 32u; d++) {
        const Access load = degree_access(true, d, (d * 3u) & 31u, 5u, 0u);
        SMEM_CHECK(Model::degree_of(load) == d,
                   "the degree-" << d << " builder produced degree "
                   << Model::degree_of(load));
        walk_single_access(h, load, 0);
        h.idle(1);
        const Access store = degree_access(false, d, (d * 5u) & 31u, 0u,
                                           0x900u + d);
        SMEM_CHECK(Model::degree_of(store) == d,
                   "the degree-" << d << " store builder produced degree "
                   << Model::degree_of(store));
        walk_single_access(h, store, 0);
        h.idle(1);
    }
}

// Back-to-back accesses: the successor pops on the FIRST cycle the port is
// free, so the busy gap between two queued accesses is exactly one cycle -- and
// exactly one cycle after the take when the predecessor held a result.
template <typename Dut>
void scenario_successor_spacing(Dut& dut) {
    Harness<Dut> h(dut);
    seed_rows(h, 0x71u, 0, 40);

    // Two stores queued together: the second's occupancy starts the cycle after
    // the first's ends, with exactly one idle cycle between them.
    const Access s0 = degree_access(false, 3u, 1u, 0u, 0x21u);
    const Access s1 = degree_access(false, 2u, 2u, 0u, 0x22u);
    Inputs push0;
    push0.push = true;
    push0.entry = s0;
    h.step(push0);
    Inputs push1;
    push1.push = true;
    push1.entry = s1;
    h.step(push1);

    std::vector<bool> busy_trace;
    for (int i = 0; i < 30; i++) {
        h.present(Inputs{});
        busy_trace.push_back(h.dut_unit_busy());
        h.advance(Inputs{});
    }
    size_t i = 0;
    while (i < busy_trace.size() && !busy_trace[i]) i++;
    SMEM_CHECK(i < busy_trace.size(), "the first queued store never started");
    size_t first_run = 0;
    while (i < busy_trace.size() && busy_trace[i]) { first_run++; i++; }
    SMEM_CHECK(first_run == 1u + 3u,
               "the first store's occupancy was " << first_run << ", not 1+3");
    size_t gap = 0;
    while (i < busy_trace.size() && !busy_trace[i]) { gap++; i++; }
    SMEM_CHECK(gap == 1u,
               "the successor waited " << gap << " cycles, not the single cycle "
               "an occupancy that ends at t+d+1 leaves before t+d+2");
    size_t second_run = 0;
    while (i < busy_trace.size() && busy_trace[i]) { second_run++; i++; }
    SMEM_CHECK(second_run == 1u + 2u,
               "the second store's occupancy was " << second_run << ", not 1+2");

    // A held LOAD result stalls its successor: the next pop is exactly one
    // cycle after the take, never before.
    quiesce(h);
    h.idle(2);
    const Access l0 = degree_access(true, 2u, 4u, 6u, 0u);
    const Access l1 = degree_access(true, 1u, 5u, 7u, 0u);
    Inputs pa;
    pa.push = true;
    pa.entry = l0;
    h.step(pa);
    Inputs pb;
    pb.push = true;
    pb.entry = l1;
    h.step(pb);
    h.idle_until([](const Model& m) { return m.res_valid; }, 20, "the first result");
    for (int i = 0; i < 6; i++) {
        h.present(Inputs{});
        SMEM_CHECK(h.dut_wb_valid(), "the held result vanished");
        SMEM_CHECK(static_cast<uint32_t>(dut.wb_dest_q) == 6u,
                   "the successor's result overtook the held one");
        h.advance(Inputs{});
    }
    Inputs take;
    take.wb_take = true;
    h.step(take);
    // The take cycle frees the port; the successor pops on the very next cycle
    // and its occupancy starts one after that.
    h.present(Inputs{});
    SMEM_CHECK(!h.dut_unit_busy(), "the take did not free the port");
    h.advance(Inputs{});
    h.present(Inputs{});
    SMEM_CHECK(h.dut_unit_busy(),
               "the successor did not pop on the cycle after the take");
    h.advance(Inputs{});
}

// spec §5.7's two ownership windows, in both directions, plus the in-order
// FIFO's consequence: a blocked head holds back everything behind it.
template <typename Dut>
void scenario_pop_gates(Dut& dut) {
    Harness<Dut> h(dut);
    seed_rows(h, 0x3Bu, 0, 40);

    // --- a held read grant blocks a SHLD head, and the SHST behind it --------
    const Access load = degree_access(true, 2u, 6u, 4u, 0u);
    const Access store = degree_access(false, 2u, 7u, 0u, 0x31u);
    Inputs p0;
    p0.push = true;
    p0.entry = load;
    p0.strm_owned = true;
    h.step(p0);
    Inputs p1;
    p1.push = true;
    p1.entry = store;
    p1.strm_owned = true;
    h.step(p1);
    Inputs held;
    held.strm_owned = true;
    for (int i = 0; i < 12; i++) {
        h.present(held);
        SMEM_CHECK(!h.dut_unit_busy(),
                   "cycle " << h.cycle() << ": an access popped while the "
                   "streamer held the read ports");
        SMEM_CHECK(h.model().fifo_size() == 2u,
                   "the queue lost an entry while blocked");
        h.advance(held);
    }
    // Releasing lets the load run, and only then the store behind it.
    h.idle_until([](const Model& m) { return m.res_valid; }, 20,
                 "the load once the grant released");
    Inputs take;
    take.wb_take = true;
    h.step(take);
    h.idle_until([](const Model& m) { return m.eng_wr_port_busy(); }, 20,
                 "the store queued behind the load");

    // --- a held write grant blocks a SHST head, and the SHLD behind it -------
    quiesce(h);
    h.idle(2);
    const Access store2 = degree_access(false, 3u, 8u, 0u, 0x32u);
    const Access load2 = degree_access(true, 1u, 9u, 5u, 0u);
    Inputs q0;
    q0.push = true;
    q0.entry = store2;
    q0.eng_owned = true;
    h.step(q0);
    Inputs q1;
    q1.push = true;
    q1.entry = load2;
    q1.eng_owned = true;
    h.step(q1);
    Inputs eheld;
    eheld.eng_owned = true;
    for (int i = 0; i < 12; i++) {
        h.present(eheld);
        SMEM_CHECK(!h.dut_unit_busy(),
                   "cycle " << h.cycle() << ": an access popped while the "
                   "engine held the write ports");
        h.advance(eheld);
    }
    h.idle_until([](const Model& m) { return m.eng_wr_port_busy(); }, 20,
                 "the store once the write grant released");
    quiesce(h);
    h.idle(2);

    // --- the grants are INDEPENDENT under dual-port banks --------------------
    // A SHST pops while the streamer holds the read ports; a SHLD pops while
    // the engine holds the write ports.
    const Access store3 = degree_access(false, 2u, 10u, 0u, 0x33u);
    Inputs r0;
    r0.push = true;
    r0.entry = store3;
    r0.strm_owned = true;
    h.step(r0);
    Inputs sheld;
    sheld.strm_owned = true;
    h.step(sheld);       // the pop cycle
    h.present(sheld);
    SMEM_CHECK(h.dut_eng_port_busy(),
               "a SHST did not pop during a read-port grant -- the two grants "
               "are independent under dual-port banks");
    h.advance(sheld);
    quiesce(h);
    h.idle(2);

    const Access load3 = degree_access(true, 2u, 11u, 8u, 0u);
    Inputs r1;
    r1.push = true;
    r1.entry = load3;
    r1.eng_owned = true;
    h.step(r1);
    Inputs eown;
    eown.eng_owned = true;
    h.step(eown);
    h.present(eown);
    SMEM_CHECK(h.dut_strm_port_busy(),
               "a SHLD did not pop during a write-port grant -- the two grants "
               "are independent under dual-port banks");
    h.advance(eown);
    quiesce(h);
}

// The one-cycle acquisition race spec §5.7 names: on the cycle a requester
// stages its grant, this unit's committed read of that grant is still false, so
// the COMBINATIONAL acquire wire is what stops it popping into the same port.
// The tie resolves in the requester's favour, in both directions.
template <typename Dut>
void scenario_acquire_race(Dut& dut) {
    Harness<Dut> h(dut);
    seed_rows(h, 0x44u, 0, 40);

    const Access load = degree_access(true, 2u, 12u, 9u, 0u);
    Inputs push;
    push.push = true;
    push.entry = load;
    h.step(push);
    // This is the cycle the head is first visible and the pop would fire. The
    // requester's committed grant is still low; only the acquire wire is up.
    Inputs race;
    race.strm_acquire = true;
    h.present(race);
    SMEM_CHECK(!h.dut_unit_busy(), "a port read busy on the acquire cycle");
    h.advance(race);
    Inputs owned;
    owned.strm_owned = true;
    for (int i = 0; i < 6; i++) {
        h.present(owned);
        SMEM_CHECK(!h.dut_unit_busy(),
                   "cycle " << h.cycle() << ": the SHLD popped into the read "
                   "port the streamer won by one cycle");
        h.advance(owned);
    }
    h.idle_until([](const Model& m) { return m.strm_port_busy(); }, 20,
                 "the load once the grant released");
    quiesce(h);
    h.idle(2);

    const Access store = degree_access(false, 2u, 13u, 0u, 0x41u);
    Inputs spush;
    spush.push = true;
    spush.entry = store;
    h.step(spush);
    Inputs erace;
    erace.eng_acquire = true;
    h.present(erace);
    SMEM_CHECK(!h.dut_unit_busy(), "a port read busy on the acquire cycle");
    h.advance(erace);
    Inputs eowned;
    eowned.eng_owned = true;
    for (int i = 0; i < 6; i++) {
        h.present(eowned);
        SMEM_CHECK(!h.dut_unit_busy(),
                   "cycle " << h.cycle() << ": the SHST popped into the write "
                   "port the engine won by one cycle");
        h.advance(eowned);
    }
    h.idle_until([](const Model& m) { return m.eng_wr_port_busy(); }, 20,
                 "the store once the grant released");
    quiesce(h);
}

// The three port predicates and the writeback lines are documented as
// zero-logic functions of COMMITTED registers, with no combinational path from
// any input. Registering them would insert a cycle the sim does not have;
// making them combinational off an input would let a requester's own wire
// change the answer it is reading.
template <typename Dut>
void scenario_committed_outputs(Dut& dut) {
    Harness<Dut> h(dut);
    seed_rows(h, 0x66u, 0, 40);
    const Access load = degree_access(true, 4u, 14u, 12u, 0u);
    Inputs push;
    push.push = true;
    push.entry = load;
    h.step(push);
    for (int i = 0; i < 10; i++) {
        h.check_no_combinational_path(Inputs{});
        h.present(Inputs{});
        h.advance(Inputs{});
    }
    // ...including while a result is held, where a requester polling the port
    // is exactly what would be reading it.
    h.idle_until([](const Model& m) { return m.res_valid; }, 20, "the result");
    for (int i = 0; i < 4; i++) {
        h.check_no_combinational_path(Inputs{});
        h.present(Inputs{});
        h.advance(Inputs{});
    }
    Inputs take;
    take.wb_take = true;
    h.step(take);
    quiesce(h);
}

// Loser-holds (spec §5.7's writeback path): while the arbiter withholds the
// take, the buffer re-presents the SAME result indefinitely, the port stays
// busy, and the access is NOT re-executed -- proved by writing the very words
// the load read through the engine's independent write port during the hold and
// requiring the held result not to follow them.
template <typename Dut>
void scenario_loser_holds(Dut& dut) {
    Harness<Dut> h(dut);
    seed_rows(h, 0x88u, 0, 40);

    for (int hold : {1, 2, 5, 17, 40}) {
        const Access load = stride1_access(true, 0u, 21u, 0u);
        walk_single_access(h, load, hold);
        h.idle(2);
    }

    // The re-execution check. The load reads row 0; the engine then overwrites
    // row 0 while the result is held. res_data_q is a latch of what the banks
    // returned, so the held result must not move.
    const Access load = stride1_access(true, 0u, 22u, 0u);
    Inputs push;
    push.push = true;
    push.entry = load;
    h.step(push);
    h.idle_until([](const Model& m) { return m.res_valid; }, 20, "the result");
    std::array<uint32_t, kLanes> first{};
    for (int i = 0; i < kLanes; i++) first[static_cast<size_t>(i)] = h.dut_wb_lane(i);

    Inputs acq;
    acq.eng_acquire = true;
    h.step(acq);
    for (int rep = 0; rep < 3; rep++) {
        Inputs w;
        w.eng_owned = true;
        w.eng_wr_en = true;
        w.eng_wr_addr = 0;
        w.eng_wr_mask = 0xFFFFFFFFu;
        for (int b = 0; b < kBanks; b++) {
            w.eng_wr_data[static_cast<size_t>(b)] =
                0xDEAD0000u + static_cast<uint32_t>(b) + static_cast<uint32_t>(rep);
        }
        h.present(w);
        SMEM_CHECK(h.dut_wb_valid(), "the held result cleared during an engine write");
        for (int i = 0; i < kLanes; i++) {
            SMEM_CHECK(h.dut_wb_lane(i) == first[static_cast<size_t>(i)],
                       "lane " << i << " of the held result followed a bank "
                       "write -- the access was re-executed rather than "
                       "buffered");
        }
        h.advance(w);
    }
    Inputs take;
    take.wb_take = true;
    h.step(take);
    quiesce(h);
}

// spec §5.7's x0-drop: a SHLD to x0 completes the access and presents NO
// writeback, freeing the port exactly where a SHST does.
template <typename Dut>
void scenario_x0_load(Dut& dut) {
    Harness<Dut> h(dut);
    seed_rows(h, 0x99u, 0, 40);
    walk_single_access(h, stride1_access(true, 32u, 0u, 0u), 0);
    h.idle(2);
    walk_single_access(h, degree_access(true, 6u, 15u, 0u, 0u), 0);
    // The whole occupancy must have passed with the result port silent.
    for (int i = 0; i < 8; i++) {
        h.present(Inputs{});
        SMEM_CHECK(!h.dut_wb_valid(), "an x0 SHLD presented a writeback");
        h.advance(Inputs{});
    }
    REQUIRE(h.model().x0_drops == 2u);
    REQUIRE(h.model().retires == 2u);
}

// spec §5.7's clamp-tolerant no-fault path: an out-of-range lane ELECTS AND
// MERGES normally (so the degree is bit-exact), but its bank access is
// suppressed -- a load lane reads 0, a store lane is dropped.
template <typename Dut>
void scenario_out_of_range(Dut& dut) {
    Harness<Dut> h(dut);
    seed_rows(h, 0xABu, 0, kRows);

    // A store whose lanes all address words one scratchpad ABOVE the top. The
    // low bits of such a word alias exactly onto an in-range word, so a missing
    // suppression lands the data on live storage.
    Access store;
    store.is_load = false;
    store.dest = 0;
    store.active_mask = 0xFFFFFFFFu;
    for (int i = 0; i < kLanes; i++) {
        const uint32_t w = kSizeWords + 64u + static_cast<uint32_t>(i);
        store.addr[static_cast<size_t>(i)] = w << 2;
        store.st_data[static_cast<size_t>(i)] = 0xBADF00D0u + static_cast<uint32_t>(i);
    }
    std::vector<uint32_t> before = h.model().mem;
    walk_single_access(h, store, 0);
    h.idle(2);
    SMEM_CHECK(before == h.model().mem,
               "an out-of-range SHST changed the mirror model -- the model "
               "itself dropped it, so the readback below is the real check");
    // Read the aliased rows back through the stream port and require the old
    // contents. (The harness compares every bank of every read against the
    // mirror, so this is the assertion; the loop is what makes it run.)
    Inputs acq;
    acq.strm_acquire = true;
    h.step(acq);
    for (uint32_t r = 2; r <= 3; r++) {
        Inputs rd;
        rd.strm_owned = true;
        rd.strm_rd_en = true;
        rd.strm_rd_addr = r << kRowLsb;
        h.step(rd);
    }
    Inputs own;
    own.strm_owned = true;
    h.step(own);
    h.idle(1);

    // A load with out-of-range lanes: those lanes read 0, the in-range ones
    // read their word.
    Access load;
    load.is_load = true;
    load.dest = 13;
    load.active_mask = 0xFFFFFFFFu;
    for (int i = 0; i < kLanes; i++) {
        const uint32_t w = ((i % 2) == 0) ? static_cast<uint32_t>(i)
                                          : kSizeWords + static_cast<uint32_t>(i);
        load.addr[static_cast<size_t>(i)] = w << 2;
    }
    Inputs push;
    push.push = true;
    push.entry = load;
    h.step(push);
    h.idle_until([](const Model& m) { return m.res_valid; }, 40, "the result");
    for (int i = 1; i < kLanes; i += 2) {
        SMEM_CHECK(h.dut_wb_lane(i) == 0u,
                   "out-of-range lane " << i << " read " << hex(h.dut_wb_lane(i))
                   << " instead of 0");
    }
    Inputs take;
    take.wb_take = true;
    h.step(take);
    h.idle(2);

    // The DEGREE is computed on full word indices, so two DISTINCT out-of-range
    // words in one bank cost two steps -- narrowing the address to the in-range
    // field would alias them together and charge one cycle too few.
    Access mixed;
    mixed.is_load = true;
    mixed.dest = 14;
    mixed.active_mask = 0x7u;
    mixed.addr[0] = (5u * kBanks + 3u) << 2;                       // in range
    mixed.addr[1] = ((kSizeWords + 5u * kBanks + 3u)) << 2;        // aliases lane 0
    mixed.addr[2] = ((2u * kSizeWords + 5u * kBanks + 3u)) << 2;   // and again
    for (int i = 3; i < kLanes; i++) mixed.addr[static_cast<size_t>(i)] = 0;
    SMEM_CHECK(Model::degree_of(mixed) == 3u,
               "three distinct words in one bank must cost three steps, got "
               << Model::degree_of(mixed));
    walk_single_access(h, mixed, 0);
}

// The duplicate-word SHST winner. The spec is silent; the functional model
// applies a warp's stores in ASCENDING lane order, so the last write standing
// is the HIGHEST-indexed merged lane's -- and every merged lane addresses the
// same location, so only the data can differ.
template <typename Dut>
void scenario_duplicate_word_store(Dut& dut) {
    Harness<Dut> h(dut);
    seed_rows(h, 0xCDu, 0, kRows);

    const uint32_t w = 7u * kBanks + 19u;
    Access store;
    store.is_load = false;
    store.dest = 0;
    store.active_mask = (1u << 2) | (1u << 9) | (1u << 20) | (1u << 27);
    for (int i = 0; i < kLanes; i++) {
        store.addr[static_cast<size_t>(i)] = w << 2;
        store.st_data[static_cast<size_t>(i)] = 0xAA000000u + static_cast<uint32_t>(i);
    }
    // All four merge into ONE step: a fully broadcast access is degree 1.
    SMEM_CHECK(Model::degree_of(store) == 1u,
               "a fully broadcast store must be degree 1, got "
               << Model::degree_of(store));
    walk_single_access(h, store, 0);
    h.idle(2);
    SMEM_CHECK(h.model().mem[w] == 0xAA000000u + 27u,
               "the mirror expected the highest merged lane's data");

    // Read it back off the banks: the harness compares every bank against the
    // mirror, so this read is the assertion that the DUT agrees.
    Inputs acq;
    acq.strm_acquire = true;
    h.step(acq);
    Inputs rd;
    rd.strm_owned = true;
    rd.strm_rd_en = true;
    rd.strm_rd_addr = 7u << kRowLsb;
    h.step(rd);
    Inputs own;
    own.strm_owned = true;
    h.present(own);
    SMEM_CHECK(h.dut_strm_lane(19) == 0xAA000000u + 27u,
               "the duplicate-word winner was " << hex(h.dut_strm_lane(19))
               << ", not the highest merged lane's " << hex(0xAA000000u + 27u));
    h.advance(own);
    quiesce(h);
}

// The tensor streamer's frozen 1-cycle read edge: the addressed bank row lands
// on strm_rd_data_q exactly one cycle later with no logic in between, and holds
// on every cycle with no accepted read -- including while a SHST drains
// concurrently on the independent write ports.
template <typename Dut>
void scenario_streamer_passthrough(Dut& dut) {
    Harness<Dut> h(dut);
    seed_rows(h, 0xE1u, 0, kRows);

    Inputs acq;
    acq.strm_acquire = true;
    h.step(acq);

    // Back-to-back reads inside one grant window: the output stream is the
    // address stream delayed by EXACTLY one cycle, with no bubble. Checking it
    // pipelined is what distinguishes a 1-cycle read from a request/response
    // handshake that happens to take one cycle when idle.
    const std::vector<uint32_t> rows = {12u, 200u, 3u, 255u, 0u, 128u};
    for (size_t k = 0; k <= rows.size(); k++) {
        Inputs rd;
        rd.strm_owned = true;
        if (k < rows.size()) {
            rd.strm_rd_en = true;
            rd.strm_rd_addr = rows[k] << kRowLsb;
        }
        h.present(rd);
        if (k >= 1) {
            const uint32_t prev = rows[k - 1];
            for (int b = 0; b < kBanks; b++) {
                const uint32_t want =
                    generated_word(0xE1u, prev * kBanks + static_cast<uint32_t>(b));
                SMEM_CHECK(h.dut_strm_lane(b) == want,
                           "cycle " << h.cycle() << ": bank " << b
                           << " does not carry row " << prev
                           << " one cycle after its request ("
                           << hex(h.dut_strm_lane(b)) << " != " << hex(want) << ")");
            }
        }
        h.advance(rd);
    }

    // The hold: with no accepted read the port keeps its word indefinitely,
    // across a concurrently draining SHST on the write ports. The store targets
    // rows 128.. so no bank sees a same-row read and write in one cycle -- the
    // undefined corner is deliberately kept out of a data check.
    Inputs rd;
    rd.strm_owned = true;
    rd.strm_rd_en = true;
    rd.strm_rd_addr = 64u << kRowLsb;
    h.step(rd);
    std::array<uint32_t, kBanks> held{};
    Inputs own;
    own.strm_owned = true;
    h.present(own);
    for (int b = 0; b < kBanks; b++) held[static_cast<size_t>(b)] = h.dut_strm_lane(b);
    h.advance(own);

    Access store = stride1_access(false, 128u * kBanks, 0u, 0x5Au);
    Inputs push;
    push.push = true;
    push.entry = store;
    push.strm_owned = true;
    h.step(push);
    bool saw_store_drain = false;
    for (int i = 0; i < 12; i++) {
        Inputs s;
        s.strm_owned = true;
        h.present(s);
        if (h.dut_eng_port_busy()) saw_store_drain = true;
        for (int b = 0; b < kBanks; b++) {
            SMEM_CHECK(h.dut_strm_lane(b) == held[static_cast<size_t>(b)],
                       "cycle " << h.cycle() << ": bank " << b
                       << " of the held read bus moved -- write-port traffic "
                       "disturbed a stream's frozen fill");
        }
        h.advance(s);
    }
    SMEM_CHECK(saw_store_drain,
               "the concurrent SHST never drained, so the hold was not tested "
               "against write-port traffic");
    quiesce(h);
}

// The copy engine's write edge (spec §5.7 / §4.6.2): mask-selective, landing at
// the end of the write cycle, and concurrent with an in-flight SHLD drain on
// the independent read ports.
template <typename Dut>
void scenario_engine_write(Dut& dut) {
    Harness<Dut> h(dut);
    seed_rows(h, 0xF3u, 0, kRows);

    // Mask selectivity: an unmasked bank of the written row must not move.
    Inputs acq;
    acq.eng_acquire = true;
    h.step(acq);
    Inputs w;
    w.eng_owned = true;
    w.eng_wr_en = true;
    w.eng_wr_addr = 40u << kRowLsb;
    w.eng_wr_mask = 0x0F0F0F0Fu;
    for (int b = 0; b < kBanks; b++) {
        w.eng_wr_data[static_cast<size_t>(b)] = 0x5150000u + static_cast<uint32_t>(b);
    }
    h.step(w);
    h.idle(1);

    Inputs racq;
    racq.strm_acquire = true;
    h.step(racq);
    Inputs rd;
    rd.strm_owned = true;
    rd.strm_rd_en = true;
    rd.strm_rd_addr = 40u << kRowLsb;
    h.step(rd);
    Inputs own;
    own.strm_owned = true;
    h.present(own);
    for (int b = 0; b < kBanks; b++) {
        const bool masked = ((0x0F0F0F0Fu >> b) & 1u) != 0u;
        const uint32_t want =
            masked ? 0x5150000u + static_cast<uint32_t>(b)
                   : generated_word(0xF3u, 40u * kBanks + static_cast<uint32_t>(b));
        SMEM_CHECK(h.dut_strm_lane(b) == want,
                   "bank " << b << " after a masked engine write: "
                   << hex(h.dut_strm_lane(b)) << " != " << hex(want));
    }
    h.advance(own);
    h.idle(1);

    // Concurrent with a SHLD drain: the load reads rows 0..; the engine writes
    // row 200, so no bank sees a same-row read and write in one cycle and both
    // answers are defined.
    Access load = degree_access(true, 8u, 5u, 17u, 0u);
    Inputs push;
    push.push = true;
    push.entry = load;
    h.step(push);
    Inputs eacq;
    eacq.eng_acquire = true;
    h.step(eacq);
    bool overlapped = false;
    for (int i = 0; i < 10; i++) {
        Inputs ew;
        ew.eng_owned = true;
        ew.eng_wr_en = true;
        ew.eng_wr_addr = 200u << kRowLsb;
        ew.eng_wr_mask = 0xFFFFFFFFu;
        for (int b = 0; b < kBanks; b++) {
            ew.eng_wr_data[static_cast<size_t>(b)] =
                0x77000000u + static_cast<uint32_t>(i * 32 + b);
        }
        h.present(ew);
        if (h.dut_strm_port_busy()) overlapped = true;
        h.advance(ew);
    }
    SMEM_CHECK(overlapped,
               "the engine write never overlapped the SHLD drain, so the "
               "independence of the two ports was not exercised");
    h.idle_until([](const Model& m) { return m.res_valid; }, 40, "the load result");
    Inputs take;
    take.wb_take = true;
    h.step(take);
    quiesce(h);
}

// Broadcast merge and inactive lanes (spec §5.7 and §2.6): every lane reading a
// served bank's word gets that word's data, and a lane outside the active mask
// contributes nothing to the degree and reads ZERO -- which is what the
// functional model puts in its result slot.
template <typename Dut>
void scenario_broadcast_and_inactive(Dut& dut) {
    Harness<Dut> h(dut);
    seed_rows(h, 0x37u, 0, kRows);

    const uint32_t w = 11u * kBanks + 5u;
    Access bcast;
    bcast.is_load = true;
    bcast.dest = 19;
    bcast.active_mask = 0xFFFFFFFFu;
    for (int i = 0; i < kLanes; i++) bcast.addr[static_cast<size_t>(i)] = w << 2;
    SMEM_CHECK(Model::degree_of(bcast) == 1u,
               "a fully broadcast load must be degree 1");
    Inputs push;
    push.push = true;
    push.entry = bcast;
    h.step(push);
    h.idle_until([](const Model& m) { return m.res_valid; }, 20, "the result");
    for (int i = 0; i < kLanes; i++) {
        SMEM_CHECK(h.dut_wb_lane(i) == generated_word(0x37u, w),
                   "broadcast lane " << i << " read " << hex(h.dut_wb_lane(i))
                   << " instead of the served word " << hex(generated_word(0x37u, w)));
    }
    Inputs take;
    take.wb_take = true;
    h.step(take);
    h.idle(2);

    // Inactive lanes carry STALE addresses: they must neither be serviced nor
    // inflate the degree, and their result slots must read zero.
    Access sparse;
    sparse.is_load = true;
    sparse.dest = 20;
    sparse.active_mask = 0x00000005u;    // lanes 0 and 2 only
    for (int i = 0; i < kLanes; i++) {
        // Every inactive lane carries a distinct word in the SAME bank as lane
        // 0, so a residual seeded all-ones would drain far more slowly.
        const uint32_t word = (static_cast<uint32_t>(i) * kBanks) + 4u;
        sparse.addr[static_cast<size_t>(i)] = word << 2;
    }
    SMEM_CHECK(Model::degree_of(sparse) == 2u,
               "two active lanes in one bank must cost two steps, got "
               << Model::degree_of(sparse));
    walk_single_access(h, sparse, 2);
    // walk_single_access already took the result; re-run it holding so the
    // lane values can be read.
    h.idle(2);
    Inputs push2;
    push2.push = true;
    push2.entry = sparse;
    h.step(push2);
    h.idle_until([](const Model& m) { return m.res_valid; }, 20, "the result");
    for (int i = 0; i < kLanes; i++) {
        const bool active = ((sparse.active_mask >> i) & 1u) != 0u;
        const uint32_t want =
            active ? generated_word(0x37u,
                                    static_cast<uint32_t>(i) * kBanks + 4u)
                   : 0u;
        SMEM_CHECK(h.dut_wb_lane(i) == want,
                   "lane " << i << (active ? " (active)" : " (INACTIVE)")
                   << " read " << hex(h.dut_wb_lane(i)) << " != " << hex(want));
    }
    Inputs take2;
    take2.wb_take = true;
    h.step(take2);
    quiesce(h);
}

// spec §5.7's BARRIER-release visibility predicate, at its exact edges: false
// while ANY entry is queued -- even a pure-load queue, which is the documented
// conservatism -- and while a store drains; true otherwise.
template <typename Dut>
void scenario_quiescent_windows(Dut& dut) {
    Harness<Dut> h(dut);
    seed_rows(h, 0x5Cu, 0, 40);
    h.present(Inputs{});
    SMEM_CHECK(h.dut_quiescent(), "an idle unit is not quiescent");
    h.advance(Inputs{});

    // A pure-LOAD queue is still not quiescent while the entry is queued: the
    // in-order FIFO can hide a store behind a blocked load head, so the
    // predicate cannot look at the head's type.
    const Access load = degree_access(true, 3u, 21u, 4u, 0u);
    Inputs push;
    push.push = true;
    push.entry = load;
    h.step(push);
    h.present(Inputs{});
    SMEM_CHECK(!h.dut_quiescent(),
               "a queued LOAD left the store path reading quiescent -- the "
               "predicate must be conservative about what the queue holds");
    h.advance(Inputs{});
    // Once popped, a draining LOAD touches no write port, so the store path IS
    // quiescent again.
    for (int i = 0; i < 6; i++) {
        h.present(Inputs{});
        SMEM_CHECK(h.dut_quiescent(),
                   "cycle " << h.cycle() << ": a draining LOAD with an empty "
                   "queue is not on the store path");
        h.advance(Inputs{});
    }
    h.idle_until([](const Model& m) { return m.res_valid; }, 20, "the result");
    Inputs take;
    take.wb_take = true;
    h.step(take);
    h.idle(2);

    // A STORE: not quiescent from the cycle it is queued through the last cycle
    // of its occupancy, quiescent again at t+d+2.
    const uint32_t d = 4u;
    const Access store = degree_access(false, d, 22u, 0u, 0x51u);
    Inputs spush;
    spush.push = true;
    spush.entry = store;
    const int64_t p = h.cycle();
    h.step(spush);
    for (int64_t c = p + 1; c <= p + 1 + static_cast<int64_t>(d) + 1; c++) {
        h.present(Inputs{});
        SMEM_CHECK(!h.dut_quiescent(),
                   "cycle " << c << ": the store path read quiescent while a "
                   "SHST was queued or draining");
        h.advance(Inputs{});
    }
    h.present(Inputs{});
    SMEM_CHECK(h.dut_quiescent(),
               "the store path did not go quiescent at t+d+2");
    h.advance(Inputs{});
}

// The read-during-write corner (spec §5.7: no ordering guarantee;
// prim_ram_sdp artifact 4: the read word is UNDEFINED). Nothing is asserted
// about the data read; what IS asserted is the promise the contract does make
// -- the write lands.
template <typename Dut>
void scenario_rdw_write_lands(Dut& dut) {
    Harness<Dut> h(dut);
    seed_rows(h, 0x6Fu, 0, kRows);

    Inputs sacq;
    sacq.strm_acquire = true;
    h.step(sacq);
    Inputs eacq;
    eacq.eng_acquire = true;
    eacq.strm_owned = true;
    h.step(eacq);
    for (int rep = 0; rep < 4; rep++) {
        Inputs both;
        both.strm_owned = true;
        both.strm_rd_en = true;
        both.strm_rd_addr = 90u << kRowLsb;
        both.eng_owned = true;
        both.eng_wr_en = true;
        both.eng_wr_addr = 90u << kRowLsb;      // the SAME row: RDW
        both.eng_wr_mask = 0xFFFFFFFFu;
        for (int b = 0; b < kBanks; b++) {
            both.eng_wr_data[static_cast<size_t>(b)] =
                0x1234000u + static_cast<uint32_t>(rep * 32 + b);
        }
        h.step(both);
    }
    h.idle(2);
    // Read the row on a clean cycle: the last write must have landed.
    Inputs racq;
    racq.strm_acquire = true;
    h.step(racq);
    Inputs rd;
    rd.strm_owned = true;
    rd.strm_rd_en = true;
    rd.strm_rd_addr = 90u << kRowLsb;
    h.step(rd);
    Inputs own;
    own.strm_owned = true;
    h.present(own);
    for (int b = 0; b < kBanks; b++) {
        const uint32_t want = 0x1234000u + static_cast<uint32_t>(3 * 32 + b);
        SMEM_CHECK(h.dut_strm_lane(b) == want,
                   "bank " << b << ": a write racing a read of the same row did "
                   "not land (" << hex(h.dut_strm_lane(b)) << " != "
                   << hex(want) << ")");
    }
    h.advance(own);
}

// spec §5.7's carve-out from the misaligned-access fault: SHLD/SHST are
// word-only and the backend masks the low two bits, so a non-4-byte-aligned
// address silently maps to its containing word.
template <typename Dut>
void scenario_misaligned(Dut& dut) {
    Harness<Dut> h(dut);
    seed_rows(h, 0x7Au, 0, kRows);

    const uint32_t base = 30u * kBanks;
    Access store;
    store.is_load = false;
    store.dest = 0;
    store.active_mask = 0xFFFFFFFFu;
    for (int i = 0; i < kLanes; i++) {
        const uint32_t word = base + static_cast<uint32_t>(i);
        store.addr[static_cast<size_t>(i)] = (word << 2) | static_cast<uint32_t>(i & 3);
        store.st_data[static_cast<size_t>(i)] = 0x3300u + static_cast<uint32_t>(i);
    }
    // The masking is what keeps this conflict-free: 32 consecutive WORDS hit
    // 32 banks once each, however the sub-word offsets fall.
    SMEM_CHECK(Model::degree_of(store) == 1u,
               "misaligned stride-1 addresses must still be degree 1, got "
               << Model::degree_of(store));
    walk_single_access(h, store, 0);
    h.idle(2);

    Access load;
    load.is_load = true;
    load.dest = 23;
    load.active_mask = 0xFFFFFFFFu;
    for (int i = 0; i < kLanes; i++) {
        const uint32_t word = base + static_cast<uint32_t>(i);
        load.addr[static_cast<size_t>(i)] = (word << 2) | static_cast<uint32_t>((i + 1) & 3);
    }
    Inputs push;
    push.push = true;
    push.entry = load;
    h.step(push);
    h.idle_until([](const Model& m) { return m.res_valid; }, 20, "the result");
    for (int i = 0; i < kLanes; i++) {
        SMEM_CHECK(h.dut_wb_lane(i) == 0x3300u + static_cast<uint32_t>(i),
                   "misaligned lane " << i << " did not map to its containing "
                   "word: " << hex(h.dut_wb_lane(i)));
    }
    Inputs take;
    take.wb_take = true;
    h.step(take);
    quiesce(h);
}

// spec §5.7's exemption from the global writeback-stall freeze. The unit has NO
// stall port, so the check is that its schedule is a function of nothing but
// its own state: with every producer edge held quiescent -- no push, no
// acquire, no read or write enable -- the drain still advances on its exact
// cycles, the pops still fire, and a wb_take is honored on an otherwise
// completely idle cycle.
template <typename Dut>
void scenario_freeze_exemption(Dut& dut) {
    Harness<Dut> h(dut);
    seed_rows(h, 0x4Eu, 0, 40);

    const uint32_t d = 6u;
    const Access load = degree_access(true, d, 24u, 25u, 0u);
    const Access store = degree_access(false, 2u, 25u, 0u, 0x61u);
    Inputs p0;
    p0.push = true;
    p0.entry = load;
    h.step(p0);
    Inputs p1;
    p1.push = true;
    p1.entry = store;
    h.step(p1);

    // From here every producer is silent. The drain must still complete on
    // schedule: the load pops at p0+1, so its result reads high at p0+1+d+2.
    h.idle_until([](const Model& m) { return m.res_valid; },
                 static_cast<int>(d) + 6, "the result under a silent producer set");
    // The successor SHST has NOT popped -- the held load owns the unit.
    SMEM_CHECK(!h.dut_eng_port_busy(),
               "the queued SHST popped while a load result was still held");
    SMEM_CHECK(h.model().fifo_size() == 1u, "the queued SHST was lost");
    for (int i = 0; i < 9; i++) {
        h.present(Inputs{});
        SMEM_CHECK(h.dut_wb_valid(),
                   "the result did not survive a run of fully idle cycles");
        h.advance(Inputs{});
    }
    Inputs take;
    take.wb_take = true;
    h.step(take);
    // The take retires the access on an otherwise idle cycle, and the store
    // behind it pops the very next cycle.
    h.present(Inputs{});
    SMEM_CHECK(!h.dut_unit_busy(), "the take on an idle cycle did not retire");
    h.advance(Inputs{});
    h.present(Inputs{});
    SMEM_CHECK(h.dut_eng_port_busy(),
               "the queued SHST did not pop the cycle after the take");
    h.advance(Inputs{});
    quiesce(h);
}

// The decoupling FIFO at its capacity (spec §5.7's shared_mem_fifo_depth = 4):
// occupancy accounting, and in-order retirement with no loss and no reorder
// once the blocking grant releases.
template <typename Dut>
void scenario_fifo_capacity(Dut& dut) {
    Harness<Dut> h(dut);
    seed_rows(h, 0x2Fu, 0, 40);

    // A held read grant keeps the load head from popping, so the queue fills.
    for (uint32_t i = 0; i < 4u; i++) {
        Inputs push;
        push.push = true;
        push.entry = degree_access(true, 1u + i, (i * 4u) & 31u, 4u + i, 0u);
        push.strm_owned = true;
        h.present(push);
        SMEM_CHECK(h.model().fifo_size() == i,
                   "fifo_size_q before push " << i << " was " << h.model().fifo_size());
        SMEM_CHECK(!h.dut_fifo_full(),
                   "fifo_full_q asserted before the fourth entry landed");
        h.advance(push);
    }
    Inputs held;
    held.strm_owned = true;
    h.present(held);
    SMEM_CHECK(h.dut_fifo_full(), "fifo_full_q did not assert at DEPTH entries");
    SMEM_CHECK(h.model().fifo_size() == 4u, "fifo_size_q did not reach DEPTH");
    h.advance(held);

    // Release: each entry runs in turn, in order, none lost.
    std::vector<uint32_t> order;
    for (int i = 0; i < 200 && order.size() < 4u; i++) {
        Inputs in;
        in.wb_take = h.model().res_valid;
        if (in.wb_take) {
            h.present(in);
            order.push_back(static_cast<uint32_t>(dut.wb_dest_q));
            h.advance(in);
        } else {
            h.step(in);
        }
    }
    SMEM_CHECK(order.size() == 4u,
               "only " << order.size() << " of the four queued loads retired");
    for (uint32_t i = 0; i < 4u; i++) {
        SMEM_CHECK(order[i] == 4u + i,
                   "retirement " << i << " carried dest " << order[i]
                   << ", not " << (4u + i) << " -- the FIFO reordered");
    }
}

// ===========================================================================
// Randomized soak
// ===========================================================================
//
// Everything above is directed at one claim each; this drives all four edges
// together for thousands of accesses, with the harness comparing every output
// every cycle and a mirror scratchpad valuing every word that is defined. The
// grant windows follow the spec's protocol (acquire only against a free port,
// read/write only under the grant), the wb_take is withheld at random, and the
// address regimes span conflict-free, broadcast, worst case, out-of-range and
// misaligned. A final full readback of all 8192 words through the stream port
// checks the storage the whole run wrote.
template <typename Dut>
void scenario_soak(Dut& dut, uint32_t seed, int target_accesses, Coverage* out) {
    Harness<Dut> h(dut);
    uint32_t rng = seed;
    seed_rows(h, seed ^ 0x5A5Au, 0, kRows);

    bool strm_owned = false;
    int strm_left = 0;
    bool eng_owned = false;
    int eng_left = 0;

    for (int guard = 0; guard < 400000; guard++) {
        if (h.cov.accesses >= static_cast<uint64_t>(target_accesses)) break;
        Inputs in;

        if (strm_owned) {
            in.strm_owned = true;
            if (strm_left > 0) {
                in.strm_rd_en = true;
                in.strm_rd_addr = (next_rand(rng) % kRows) << kRowLsb;
            }
        } else if ((next_rand(rng) % 12u) == 0u && !h.model().strm_port_busy()) {
            in.strm_acquire = true;
        }

        if (eng_owned) {
            in.eng_owned = true;
            if (eng_left > 0) {
                in.eng_wr_en = true;
                // Deliberately aimed at the row the stream is reading part of
                // the time: the undefined read-during-write corner must be
                // REACHED even though nothing may be asserted about what comes
                // back from it.
                in.eng_wr_addr = (in.strm_rd_en && (next_rand(rng) % 3u) == 0u)
                                     ? in.strm_rd_addr
                                     : ((next_rand(rng) % kRows) << kRowLsb);
                in.eng_wr_mask = next_rand(rng);
                for (int b = 0; b < kBanks; b++) {
                    in.eng_wr_data[static_cast<size_t>(b)] = next_rand(rng);
                }
            }
        } else if ((next_rand(rng) % 12u) == 0u && !h.model().eng_wr_port_busy()) {
            in.eng_acquire = true;
        }

        if (!h.model().fifo_full() && (next_rand(rng) % 3u) != 0u) {
            in.push = true;
            in.entry = random_access(rng);
        }
        if (h.model().res_valid && (next_rand(rng) % 4u) != 0u) {
            in.wb_take = true;
        }

        const bool did_acquire_r = in.strm_acquire;
        const bool did_acquire_w = in.eng_acquire;
        h.step(in);

        if (did_acquire_r) {
            strm_owned = true;
            strm_left = 1 + static_cast<int>(next_rand(rng) % 4u);
        } else if (strm_owned) {
            if (strm_left > 0) strm_left--;
            if (strm_left == 0) strm_owned = false;
        }
        if (did_acquire_w) {
            eng_owned = true;
            eng_left = 1 + static_cast<int>(next_rand(rng) % 4u);
        } else if (eng_owned) {
            if (eng_left > 0) eng_left--;
            if (eng_left == 0) eng_owned = false;
        }
    }

    quiesce(h);
    h.idle(2);

    // Full readback: every one of the 8192 words, off the banks, against the
    // mirror the run maintained. The harness compares every bank of every
    // accepted read, so the loop IS the assertion.
    Inputs acq;
    acq.strm_acquire = true;
    h.step(acq);
    for (uint32_t r = 0; r < kRows; r++) {
        Inputs rd;
        rd.strm_owned = true;
        rd.strm_rd_en = true;
        rd.strm_rd_addr = r << kRowLsb;
        h.step(rd);
    }
    Inputs own;
    own.strm_owned = true;
    h.step(own);

    h.cov.rdw_corners = h.model().rdw_corners;
    if (out != nullptr) *out = h.cov;
}

}  // namespace smem_unit_tb
