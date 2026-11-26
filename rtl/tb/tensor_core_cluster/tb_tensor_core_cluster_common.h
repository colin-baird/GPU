// Directed scenario suite for rtl/core/tensor_core_cluster.sv, shared by the L1 testbench
// (tb_tensor_core_cluster.cpp, with every tensor unit's checker and the cluster checker bound
// in) and the mutation gate's driver (tb_tensor_core_cluster_mutant.cpp, against the mutant
// copy, no checker bound).
//
// WHAT THIS SUITE IS FOR. Each tensor unit has its own suite against its own port contract.
// What none of them can see is whether the contracts line up when the units are wires: the
// weight plane tensor_stage exports, the slot tensor_seq sends with each beat, and the row 0
// tensor_array finds with its own beat counter are three independent schedules with no
// handshake between them, and tensor_drain's accumulate walk and the array's output rows meet
// at tensor_mem's port on schedule alone. Every scenario here is a claim about that
// composition.
//
// THE REFERENCES. Values: the functional model (execute_tmma_tile and FunctionalTensorMemory's
// accumulate / overwrite semantics), read back through the TMEMRD port after the pipe drains.
// Timing: spec §4.6.1's pinned cycle table, never the RTL's observed behaviour. A cold TMMA is
// anchored on an OUTER port: its fill's first scratchpad read R is on smem_rd_en, the fill was
// decided at R - 1, and §4.6.1 puts the start gate at S = F + 1 + max(fill_reads, readout
// depth) = R + 8; from S the table pins row i's beat at S + 1 + i, the weight commit at S + 2,
// row i's exit at S + 7 + i, its accumulate write at S + 10 + i and the completion at S + 25.
//
// THE FREEZE IS COUNTED IN LOGICAL CYCLES. A frozen cycle is not a cycle (§4.7): every event
// is recorded at the harness's logical clock, which does not advance on a frozen cycle, so the
// claim "a freeze shifts everything by exactly the frozen count" is the claim that the logical
// schedule of a frozen run equals the unfrozen table. A freeze is planned AT a logical cycle:
// the cycles presenting that logical state are frozen k times before the accepted one, so a
// freeze at S + 2 freezes the commit cycle itself.
//
// THE SCRATCHPAD is a harness model with the bank array's port semantics (spec §5.7): a read
// enabled on cycle t presents the addressed bank row during t + 1 and the bus holds otherwise.
// Its image is the address-keyed generator the oracle reads, so a fill that read the wrong row
// at the wrong cycle shows up as a value divergence.
#pragma once

#include "catch.hpp"
#include "verilated.h"

#include "replay_support.h"
#include "stall_pin.h"

#include "gpu_sim/functional/alu.h"
#include "gpu_sim/functional/tensor_memory.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <deque>
#include <functional>
#include <map>
#include <memory>
#include <random>
#include <set>
#include <sstream>
#include <string>
#include <vector>

namespace tcc_tb {

using rtl_replay::generated_byte;
using rtl_replay::generated_tile;
using rtl_replay::generated_tmemld_row;

// ---------------------------------------------------------------------------
// Constants, restated from spec §4.6.1 / §5.7 / §7.1, never read from the DUT
// ---------------------------------------------------------------------------
constexpr int64_t kDim = 16;
constexpr int64_t kArrayLat = 1 + 3 + 2;         // input stage + MAC + sum (L)
constexpr int64_t kRmw = 3;                      // tmem_rmw_pipeline_depth (R)
constexpr int64_t kTmmaLat = kDim + kArrayLat + kRmw;   // 25
constexpr int64_t kFillReads = 8;                // 4 weight + 4 activation bank rows
constexpr int64_t kReadoutDepth = 3;             // tensor_stage_readout_depth
// S = F + 1 + max(fill_reads, depth) with F = R - 1.
constexpr int64_t kStartAfterFirstRead =
    std::max(kFillReads, kReadoutDepth);
constexpr int64_t kCommitAfterStart = 1 + 1;     // a_start + input stage
constexpr int64_t kSlots = 2;
constexpr uint32_t kRowBytes = 64;
constexpr uint32_t kTmemRows = 512;
constexpr int kTmemCols = 32;
constexpr int kRdLatency = 2;
constexpr int kBankWords = 16;

using Row32 = std::array<uint32_t, kTmemCols>;

#define TCC_CHECK(cond, msg)           \
    do {                               \
        if (!(cond)) {                 \
            FAIL(msg);                 \
        }                              \
    } while (0)

// ---------------------------------------------------------------------------
// Ops
// ---------------------------------------------------------------------------
enum class Kind : uint32_t { Tmma = 0, Tmemld = 1, Tmemz = 2 };

struct Op {
    Kind kind = Kind::Tmma;
    uint32_t warp = 1;
    uint32_t row = 0;
    bool hi = false;
    uint32_t a_base = 0;
    uint32_t b_base = 0;
};

// tensor_pkg::tensor_cmd_t, field for field.
inline uint64_t pack_cmd(const Op& op) {
    return (static_cast<uint64_t>(static_cast<uint32_t>(op.kind) & 0x3u) << 46) |
           (static_cast<uint64_t>(op.warp & 0x7u) << 43) |
           (static_cast<uint64_t>(op.row & 0xFFFu) << 31) |
           (static_cast<uint64_t>(op.hi ? 1u : 0u) << 30) |
           (static_cast<uint64_t>(op.a_base & 0x7FFFu) << 15) |
           static_cast<uint64_t>(op.b_base & 0x7FFFu);
}

// A 64 B-aligned tile base (spec §4.6.1's operand rule), distinct per index, varying the
// §2.2 swizzle key ((base >> 8) & 7) and the within-256 B offset.
inline uint32_t tile_base(uint32_t i) {
    return ((i * 37u + 5u) % 118u) * 256u + (i % 4u) * kRowBytes;
}

inline Op tmma(uint32_t idx, uint32_t row, bool hi = false, uint32_t warp = 1) {
    Op op;
    op.kind = Kind::Tmma;
    op.warp = warp;
    op.row = row;
    op.hi = hi;
    op.a_base = tile_base(2 * idx);
    op.b_base = tile_base(2 * idx + 1);
    return op;
}

inline Op tmemld(uint32_t row, uint32_t base, uint32_t warp = 2) {
    Op op;
    op.kind = Kind::Tmemld;
    op.warp = warp;
    op.row = row;
    op.a_base = base;
    return op;
}

inline Op tmemz(uint32_t row, uint32_t warp = 3) {
    Op op;
    op.kind = Kind::Tmemz;
    op.warp = warp;
    op.row = row;
    return op;
}

// ---------------------------------------------------------------------------
// Observation probes: the build-specific accessor for each internal net, specialized
// beside each Verilated class (the hierarchical names carry the top module's name).
// ---------------------------------------------------------------------------
template <typename Dut>
struct Probe;

// Defines Probe<DUT> for a top module named TOP; the nets are made readable by
// tensor_core_cluster_probe.vlt.
#define TCC_DEFINE_PROBE(DUT, TOP)                                                  \
    template <>                                                                     \
    struct Probe<DUT> {                                                             \
        static bool str_take(const DUT& d) {                                        \
            return d.rootp->TOP##__DOT__str_take != 0;                              \
        }                                                                           \
        static bool str_valid(const DUT& d) {                                       \
            return d.rootp->TOP##__DOT__str_valid != 0;                             \
        }                                                                           \
        static uint64_t str_cmd(const DUT& d) {                                     \
            return static_cast<uint64_t>(d.rootp->TOP##__DOT__str_cmd);             \
        }                                                                           \
        static uint32_t str_slot(const DUT& d) {                                    \
            return d.rootp->TOP##__DOT__str_slot;                                   \
        }                                                                           \
        static bool arr_valid(const DUT& d) {                                       \
            return d.rootp->TOP##__DOT__u_array__DOT__a_row_valid_q != 0;           \
        }                                                                           \
        static uint32_t arr_slot(const DUT& d) {                                    \
            return d.rootp->TOP##__DOT__u_array__DOT__a_row_slot_q;                 \
        }                                                                           \
        static uint32_t arr_commit(const DUT& d) {                                  \
            return d.rootp->TOP##__DOT__u_array__DOT__commit_q;                     \
        }                                                                           \
        static uint32_t arr_cnt(const DUT& d) {                                     \
            return d.rootp->TOP##__DOT__u_array__DOT__cnt_q;                        \
        }                                                                           \
        static bool arr_out_valid(const DUT& d) {                                   \
            return d.rootp->TOP##__DOT__u_array__DOT__out_row_valid_q != 0;         \
        }                                                                           \
        static bool acc_valid(const DUT& d) {                                       \
            return d.rootp->TOP##__DOT__acc_valid_q != 0;                           \
        }                                                                           \
        static bool tmem_write(const DUT& d) {                                      \
            return d.rootp->TOP##__DOT__u_tmem__DOT__acc_commit_valid_q != 0;       \
        }                                                                           \
    }

// ---------------------------------------------------------------------------
// Event log, all at logical (accepted-cycle) time
// ---------------------------------------------------------------------------
struct Events {
    std::vector<int64_t> reads;
    std::vector<uint32_t> read_addr;
    std::vector<int64_t> takes;       // TMMA takes (S)
    std::vector<uint32_t> take_slot;
    std::vector<int64_t> beats;       // accepted beats at the array port
    std::vector<uint32_t> beat_slot;
    std::vector<int64_t> commits;     // accepted commit-marker cycles
    std::vector<int64_t> exits;       // accepted array output-row cycles
    std::vector<int64_t> writes;      // accepted accumulate write presentations
    std::vector<int64_t> comps;       // completions
    std::vector<int64_t> comp_real;   // the same, at real time
};

inline std::string fmt_set(const std::vector<int64_t>& v) {
    std::ostringstream o;
    o << "{";
    for (size_t i = 0; i < v.size(); i++) {
        if (i) o << ",";
        if (i >= 40) {
            o << "...(" << v.size() << ")";
            break;
        }
        o << v[i];
    }
    o << "}";
    return o.str();
}

inline std::vector<int64_t> sorted_union(std::vector<int64_t> v) {
    std::sort(v.begin(), v.end());
    v.erase(std::unique(v.begin(), v.end()), v.end());
    return v;
}

// ---------------------------------------------------------------------------
// The harness
// ---------------------------------------------------------------------------
template <typename Dut>
class Cluster {
public:
    using P = Probe<Dut>;

    std::unique_ptr<Dut> owner;
    Dut& dut;
    uint32_t seed;
    int64_t cycle = 0;     // real
    int64_t logical = 0;   // accepted cycles
    Events ev;
    gpu_sim::FunctionalTensorMemory ref{kTmemRows};
    std::vector<Op> dispatched;

    // Freeze plan: logical cycle -> frozen-cycle count before the accepted one.
    std::map<int64_t, int> freeze_plan;
    // Optional per-cycle freeze source (random storms); consulted on unplanned cycles.
    std::function<bool()> freeze_fn;
    // Ops to dispatch, keyed by the earliest logical cycle; dispatched one per accepted
    // cycle in key order, never into a full queue.
    std::multimap<int64_t, Op> dispatch_plan;

    explicit Cluster(uint32_t seed_in)
        : owner(new Dut), dut(*owner), seed(seed_in) {
        idle_inputs();
        rtl_replay::drive_stall(dut, false);
        for (int w = 0; w < kBankWords; w++) dut.smem_rd_data_q[w] = 0;
        dut.rst_n = 0;
        dut.clk = 0;
        dut.eval();
        for (int i = 0; i < 4; i++) {
            dut.clk = 1;
            dut.eval();
            dut.clk = 0;
            dut.eval();
        }
        dut.rst_n = 1;
        dut.eval();
    }

    ~Cluster() { dut.final(); }

    void idle_inputs() {
        dut.disp_valid_q = 0;
        dut.disp_cmd_q = 0;
        dut.rd_valid_q = 0;
        dut.rd_row_q = 0;
        dut.zero_start = 0;
        dut.smem_port_busy_q = 0;
    }

    uint32_t smem_word(uint32_t word_index) const {
        uint32_t w = 0;
        for (uint32_t b = 0; b < 4; b++) {
            w |= static_cast<uint32_t>(generated_byte(seed, word_index * 4 + b))
                 << (8 * b);
        }
        return w;
    }

    // ---- one cycle ------------------------------------------------------------
    // Returns whether the cycle was frozen.
    bool step() {
        bool frozen = false;
        if (pending_freeze_ == 0 && applied_.count(logical) == 0) {
            auto it = freeze_plan.find(logical);
            if (it != freeze_plan.end()) {
                pending_freeze_ = it->second;
                applied_.insert(logical);
            }
        }
        if (pending_freeze_ > 0) {
            frozen = true;
            pending_freeze_--;
        } else if (freeze_fn) {
            frozen = freeze_fn();
        }
        rtl_replay::drive_stall(dut, frozen);

        dut.disp_valid_q = 0;
        dut.disp_cmd_q = 0;
        if (!frozen) {
            while (!dispatch_plan.empty() && dispatch_plan.begin()->first <= logical) {
                ready_.push_back(dispatch_plan.begin()->second);
                dispatch_plan.erase(dispatch_plan.begin());
            }
            if (!ready_.empty() && dut.full_q == 0) {
                const Op op = ready_.front();
                ready_.pop_front();
                dut.disp_valid_q = 1;
                dut.disp_cmd_q = pack_cmd(op);
                apply_oracle(op);
                dispatched.push_back(op);
            }
        }

        dut.clk = 0;
        dut.eval();
        monitor(frozen);
        const bool rd = dut.smem_rd_en != 0;
        const uint32_t addr = static_cast<uint32_t>(dut.smem_rd_addr);
        dut.clk = 1;
        dut.eval();
        if (rd) {
            const uint32_t row = addr / kRowBytes;
            for (int w = 0; w < kBankWords; w++) {
                dut.smem_rd_data_q[w] =
                    smem_word(row * kBankWords + static_cast<uint32_t>(w));
            }
        }
        cycle++;
        if (!frozen) logical++;
        return frozen;
    }

    void run(int64_t cycles) {
        for (int64_t i = 0; i < cycles; i++) step();
    }

    // Steps until `pred` holds after a step, failing rather than hanging.
    void run_until(const std::function<bool()>& pred, int max_cycles, const char* what) {
        for (int i = 0; i < max_cycles; i++) {
            step();
            if (pred()) return;
        }
        FAIL("timed out after " << max_cycles << " cycles waiting for " << what);
    }

    // Every dispatched op completed and the pipe is quiet.
    void drain() {
        run_until([&]() {
            return dispatch_plan.empty() && ready_.empty() &&
                   ev.comps.size() == dispatched.size();
        }, 4000, "every dispatched op to complete");
        // Nothing may complete twice, so a few more cycles must add nothing.
        const size_t n = ev.comps.size();
        freeze_fn = nullptr;
        run(40);
        TCC_CHECK(ev.comps.size() == n, "a completion fired with nothing in flight");
    }

    // ---- bring-up ------------------------------------------------------------
    void zero_tmem() {
        idle_inputs();
        dut.zero_start = 1;
        dut.clk = 0;
        dut.eval();
        dut.clk = 1;
        dut.eval();
        dut.zero_start = 0;
        cycle++;
        logical++;
        for (int i = 0; i < 4000 && dut.zero_busy_q != 0; i++) step();
        TCC_CHECK(dut.zero_busy_q == 0, "the TMEM zero sweep did not finish");
        run(2);
    }

    void bring_up() {
        run(2);
        zero_tmem();
        run(4);
        ev = Events{};
        reset_monitor();
    }

    // ---- readback -----------------------------------------------------------
    Row32 read_tmem(uint32_t row) {
        freeze_fn = nullptr;
        dut.rd_valid_q = 1;
        dut.rd_row_q = static_cast<uint16_t>(row & 0xFFFu);
        rtl_replay::drive_stall(dut, false);
        dut.clk = 0;
        dut.eval();
        TCC_CHECK(dut.rd_stall == 0, "TMEMRD row " << row << " denied in a quiet pipe");
        dut.clk = 1;
        dut.eval();
        dut.rd_valid_q = 0;
        cycle++;
        logical++;
        for (int i = 0; i < kRdLatency - 1; i++) {
            dut.clk = 0;
            dut.eval();
            dut.clk = 1;
            dut.eval();
            cycle++;
            logical++;
        }
        dut.clk = 0;
        dut.eval();
        TCC_CHECK(dut.rd_data_valid_q != 0, "TMEMRD row " << row << " returned no data");
        Row32 got{};
        for (int c = 0; c < kTmemCols; c++) got[static_cast<size_t>(c)] = dut.rd_data_q[c];
        dut.clk = 1;
        dut.eval();
        cycle++;
        logical++;
        return got;
    }

    // Reads every TMEM row and returns the rows that differ from the oracle.
    std::vector<uint32_t> mismatched_rows() {
        std::vector<uint32_t> bad;
        for (uint32_t r = 0; r < kTmemRows; r++) {
            if (read_tmem(r) != ref.read_row(r)) bad.push_back(r);
        }
        return bad;
    }

    void check_tmem(const char* what) {
        const std::vector<uint32_t> bad = mismatched_rows();
        if (!bad.empty()) {
            std::ostringstream o;
            for (size_t i = 0; i < bad.size() && i < 24; i++) o << bad[i] << " ";
            FAIL(what << ": " << bad.size() << " TMEM row(s) differ from the functional "
                 "oracle: " << o.str());
        }
    }

    void schedule(int64_t at_logical, const Op& op) { dispatch_plan.emplace(at_logical, op); }
    void freeze(int64_t at_logical, int count) { freeze_plan[at_logical] += count; }

private:
    int pending_freeze_ = 0;
    std::set<int64_t> applied_;
    std::deque<Op> ready_;

    // Per-run slot monitor state.
    int beat_in_run_ = 0;
    size_t next_run_ = 0;
    uint32_t run_slot_ = 0;

    void reset_monitor() {
        beat_in_run_ = 0;
        next_run_ = 0;
    }

    void apply_oracle(const Op& op) {
        switch (op.kind) {
        case Kind::Tmma: {
            const auto product = gpu_sim::execute_tmma_tile(
                generated_tile(seed, op.a_base), generated_tile(seed, op.b_base));
            for (uint32_t k = 0; k < kDim; k++) {
                ref.accumulate_half(op.row + k, op.hi, product[k].data());
            }
            break;
        }
        case Kind::Tmemld:
            ref.load_row(op.row, generated_tmemld_row(seed, op.a_base));
            break;
        case Kind::Tmemz:
            ref.zero_row(op.row);
            break;
        }
    }

    void monitor(bool frozen) {
        if (dut.smem_rd_en != 0) {
            TCC_CHECK(!frozen, "cycle " << cycle << ": a scratchpad read on a frozen cycle");
            ev.reads.push_back(logical);
            ev.read_addr.push_back(static_cast<uint32_t>(dut.smem_rd_addr));
        }
        const uint64_t cmd = P::str_cmd(dut);
        const uint32_t op = static_cast<uint32_t>((cmd >> 46) & 0x3u);
        if (P::str_take(dut) && P::str_valid(dut) && op == 0u) {
            TCC_CHECK(!frozen, "cycle " << cycle << ": a TMMA taken on a frozen cycle");
            ev.takes.push_back(logical);
            ev.take_slot.push_back(P::str_slot(dut));
        }
        // Design note invariant 1 at every cycle, frozen ones included: tensor_drain's
        // accumulate drive and the array's output row are one beat.
        TCC_CHECK(P::acc_valid(dut) == P::arr_out_valid(dut),
                  "cycle " << cycle << " (logical " << logical << "): the drain's "
                  "accumulate drive (" << P::acc_valid(dut) << ") and the array's output "
                  "row valid (" << P::arr_out_valid(dut) << ") disagree");
        const uint32_t commit = P::arr_commit(dut);
        TCC_CHECK(commit == 0u || commit == 0xFFFFu,
                  "cycle " << cycle << ": the array's per-unit commit replicas disagree ("
                  << commit << ")");
        if (dut.comp_valid != 0) {
            TCC_CHECK(!frozen, "cycle " << cycle << ": a completion on a frozen cycle");
            ev.comps.push_back(logical);
            ev.comp_real.push_back(cycle);
        }
        if (frozen) return;
        if (P::arr_valid(dut)) {
            const uint32_t slot = P::arr_slot(dut);
            ev.beats.push_back(logical);
            ev.beat_slot.push_back(slot);
            // Slot agreement at the array's port: every beat of a run carries the slot the
            // staging buffer presented for that op at its take.
            if (beat_in_run_ == 0) {
                TCC_CHECK(next_run_ < ev.take_slot.size(),
                          "logical " << logical << ": a beat reached the array with no "
                          "TMMA taken for it");
                run_slot_ = ev.take_slot[next_run_++];
            }
            TCC_CHECK(slot == run_slot_,
                      "logical " << logical << ": beat " << beat_in_run_ << " of a run "
                      "reached the array with slot " << slot << ", but the run's op was "
                      "taken with slot " << run_slot_);
            beat_in_run_ = (beat_in_run_ + 1) % static_cast<int>(kDim);
        }
        if (commit != 0u) ev.commits.push_back(logical);
        if (P::arr_out_valid(dut)) ev.exits.push_back(logical);
        if (P::tmem_write(dut)) ev.writes.push_back(logical);
    }
};

// ---------------------------------------------------------------------------
// The §4.6.1 table for a set of TMMA starts
// ---------------------------------------------------------------------------
struct Schedule {
    std::vector<int64_t> beats, commits, exits, writes, comps;
};

inline Schedule table_for(const std::vector<int64_t>& starts) {
    Schedule s;
    for (int64_t S : starts) {
        for (int64_t i = 0; i < kDim; i++) {
            s.beats.push_back(S + 1 + i);
            s.exits.push_back(S + 1 + i + kArrayLat);
            s.writes.push_back(S + 1 + i + kArrayLat + kRmw);
        }
        s.commits.push_back(S + kCommitAfterStart);
        s.comps.push_back(S + kTmmaLat);
    }
    s.beats = sorted_union(s.beats);
    s.exits = sorted_union(s.exits);
    s.writes = sorted_union(s.writes);
    s.comps = sorted_union(s.comps);
    return s;
}

// Requires the recorded TMMA events to equal the table for `starts` exactly. With
// `tmma_only`, the completions must equal the table too (no move completes in between).
template <typename Dut>
void check_table(const Cluster<Dut>& c, const std::vector<int64_t>& starts, bool tmma_only,
                 const std::string& what) {
    const Schedule want = table_for(starts);
    INFO(what);
    TCC_CHECK(c.ev.takes == starts, "TMMA starts " << fmt_set(c.ev.takes)
              << ", the table's " << fmt_set(starts));
    TCC_CHECK(c.ev.beats == want.beats, "activation beats at the array port "
              << fmt_set(c.ev.beats) << ", the table's " << fmt_set(want.beats));
    TCC_CHECK(c.ev.commits == want.commits, "weight commits " << fmt_set(c.ev.commits)
              << ", the table's " << fmt_set(want.commits));
    TCC_CHECK(c.ev.exits == want.exits, "output-row exits " << fmt_set(c.ev.exits)
              << ", the table's " << fmt_set(want.exits));
    TCC_CHECK(c.ev.writes == want.writes, "accumulate writes presented "
              << fmt_set(c.ev.writes) << ", the table's " << fmt_set(want.writes));
    if (tmma_only) {
        TCC_CHECK(c.ev.comps == want.comps, "completions " << fmt_set(c.ev.comps)
                  << ", the table's " << fmt_set(want.comps));
    } else {
        for (int64_t t : want.comps) {
            TCC_CHECK(std::find(c.ev.comps.begin(), c.ev.comps.end(), t) != c.ev.comps.end(),
                      "no completion at " << t << " (completions " << fmt_set(c.ev.comps)
                      << ")");
        }
    }
}

// Hook the L1 build uses to read the cluster checker's hit counters before a DUT is torn
// down; the mutant build passes nothing.
template <typename Dut>
using AfterRun = std::function<void(const Dut&)>;

template <typename Dut>
void after(const AfterRun<Dut>& hook, const Cluster<Dut>& c) {
    if (hook) hook(c.dut);
}

// ===========================================================================
// Scenarios
// ===========================================================================

// Reset leaves every outward pulse and every internal edge of the composition idle, and
// the array's beat counter at row 0: a counter out of phase from reset would commit every
// tile's weights on the wrong row (design note invariant 7).
template <typename Dut>
void scenario_reset(AfterRun<Dut> hook = {}) {
    Cluster<Dut> c(0x11u);
    using P = Probe<Dut>;
    for (int i = 0; i < 16; i++) {
        c.step();
        TCC_CHECK(c.dut.full_q == 0 && c.dut.size_q == 0 && c.dut.pushes_q == 0,
                  "reset: the command queue is not empty");
        TCC_CHECK(c.dut.comp_valid == 0, "reset: a completion fired");
        TCC_CHECK(c.dut.smem_req == 0 && c.dut.smem_owned_q == 0 && c.dut.smem_rd_en == 0,
                  "reset: the scratchpad port is in use");
        TCC_CHECK(c.dut.drain_parity_valid_q == 0, "reset: drain parity status set");
        TCC_CHECK(c.dut.rd_data_valid_q == 0 && c.dut.zero_busy_q == 0,
                  "reset: TMEM port active");
        TCC_CHECK(P::arr_cnt(c.dut) == 0u, "reset: the array's beat counter is "
                  << P::arr_cnt(c.dut) << ", not row 0");
    }
    TCC_CHECK(c.ev.beats.empty() && c.ev.commits.empty() && c.ev.exits.empty() &&
              c.ev.writes.empty() && c.ev.takes.empty(),
              "reset: activity on an internal edge of an idle cluster");
    after(hook, c);
}

// One TMMA from idle runs the §4.6.1 table, anchored on its fill's first read.
template <typename Dut>
void scenario_cold_tmma(AfterRun<Dut> hook = {}) {
    for (int variant = 0; variant < 2; variant++) {
        Cluster<Dut> c(0xC0DE0000u + static_cast<uint32_t>(variant));
        c.bring_up();
        const Op op = tmma(variant, variant == 0 ? 40u : 301u, variant == 1, 5);
        c.schedule(c.logical, op);
        c.drain();
        REQUIRE(c.ev.reads.size() == static_cast<size_t>(kFillReads));
        const int64_t R = c.ev.reads.front();
        // The fill is kFillReads consecutive reads: B's bank rows ascending, then A's.
        for (int64_t k = 0; k < kFillReads; k++) {
            TCC_CHECK(c.ev.reads[static_cast<size_t>(k)] == R + k,
                      "fill read " << k << " at " << c.ev.reads[static_cast<size_t>(k)]
                      << ", not " << (R + k));
            const uint32_t base = k < 4 ? op.b_base : op.a_base;
            TCC_CHECK(c.ev.read_addr[static_cast<size_t>(k)] ==
                          base + static_cast<uint32_t>(k % 4) * kRowBytes,
                      "fill read " << k << " addressed " << c.ev.read_addr[static_cast<size_t>(k)]);
        }
        const int64_t S = R + kStartAfterFirstRead;
        check_table(c, {S}, true, "cold TMMA, S = first fill read + 8");
        TCC_CHECK(c.ev.take_slot.size() == 1 && c.ev.take_slot[0] == 0u,
                  "the first tile after reset is not in slot 0");
        c.check_tmem("cold TMMA");
        after(hook, c);
    }
}

// N TMMAs queued at once start every DIM cycles and complete every DIM cycles with no
// bubble, alternating slots; row 15 of tile n multiplies tile n's weights and row 0 of tile
// n + 1 tile n + 1's, which the oracle sees because every tile's weights differ. Rows of
// consecutive tiles overlap at distance 0 and 16 (the RMW pipe's safe cases) and both halves
// are used.
template <typename Dut>
void scenario_back_to_back(AfterRun<Dut> hook = {}) {
    Cluster<Dut> c(0xB2B00001u);
    c.bring_up();
    const int n = 6;
    const uint32_t rows[n] = {0, 0, 16, 32, 32, 200};
    for (int k = 0; k < n; k++) {
        c.schedule(c.logical, tmma(10 + k, rows[k], (k % 3) == 2, static_cast<uint32_t>(k)));
    }
    c.drain();
    REQUIRE(!c.ev.reads.empty());
    const int64_t S0 = c.ev.reads.front() + kStartAfterFirstRead;
    std::vector<int64_t> starts;
    for (int k = 0; k < n; k++) starts.push_back(S0 + kDim * k);
    check_table(c, starts, true, "back-to-back TMMAs");
    for (int k = 0; k < n; k++) {
        TCC_CHECK(c.ev.take_slot[static_cast<size_t>(k)] == static_cast<uint32_t>(k % kSlots),
                  "tile " << k << " streamed from slot " << c.ev.take_slot[static_cast<size_t>(k)]
                  << ": the two slots do not alternate");
    }
    c.check_tmem("back-to-back TMMAs");
    after(hook, c);
}

// Freezes on row 0's beat (S + 1), on the commit cycle (S + 2), straddling both, on the
// tile boundary of abutting runs and during the other slot's fill. The logical schedule is
// the unfrozen table and TMEM equals the oracle: the commit stays on row 0's capture edge and
// the drain/array pairing survives the freeze.
struct FreezeCase {
    const char* name;
    int tile;        // 0 or 1: which tile's S anchors the freeze
    int64_t offset;  // relative to that S
    int count;
};

template <typename Dut>
void scenario_freeze_matrix(AfterRun<Dut> hook = {}) {
    const FreezeCase cases[] = {
        {"one cycle on row 0's beat", 0, 1, 1},
        {"three cycles on row 0's beat", 0, 1, 3},
        {"one cycle on the commit cycle", 0, 2, 1},
        {"three cycles on the commit cycle", 0, 2, 3},
        {"row 0's beat and the commit cycle", 0, 1, 2},
        {"the start through the commit", 0, 0, 4},
        {"tile 0's last beat (tile 1's start)", 1, 0, 1},
        {"tile 1's row 0 beat", 1, 1, 1},
        {"tile 1's commit cycle", 1, 2, 2},
        {"the whole tile boundary", 1, -1, 5},
        {"tile 0's last output row", 0, kDim + kArrayLat, 2},
        {"tile 1's first accumulate write", 1, 1 + kArrayLat + kRmw, 1},
    };
    int idx = 0;
    for (const FreezeCase& fc : cases) {
        Cluster<Dut> c(0xF2EE0000u + static_cast<uint32_t>(idx++));
        c.bring_up();
        c.schedule(c.logical, tmma(30, 64));
        c.schedule(c.logical, tmma(31, 72, true));
        // S0 is known once the first fill read is on the port: R0 + 8. Tile 1 abuts it.
        c.run_until([&]() { return !c.ev.reads.empty(); }, 200, "the first fill read");
        const int64_t S0 = c.ev.reads.front() + kStartAfterFirstRead;
        const int64_t anchor = (fc.tile == 0 ? S0 : S0 + kDim) + fc.offset;
        REQUIRE(anchor > c.logical);
        c.freeze(anchor, fc.count);
        c.drain();
        INFO(fc.name);
        check_table(c, {S0, S0 + kDim}, true, fc.name);
        // The real-time completion moves by exactly the frozen count.
        TCC_CHECK(c.ev.comp_real.back() - c.ev.comps.back() == fc.count,
                  "the last completion moved by " << (c.ev.comp_real.back() - c.ev.comps.back())
                  << " real cycles, not the " << fc.count << " frozen");
        c.check_tmem(fc.name);
        after(hook, c);
    }

    // During the other slot's fill: tile 1's fill runs while tile 0 streams.
    {
        Cluster<Dut> c(0xF2EE1000u);
        c.bring_up();
        c.schedule(c.logical, tmma(32, 128));
        c.run_until([&]() { return !c.ev.reads.empty(); }, 200, "the first fill read");
        const int64_t S0 = c.ev.reads.front() + kStartAfterFirstRead;
        // Dispatched late enough that its fill lands in the middle of tile 0's stream.
        c.schedule(c.ev.reads.front() + 10, tmma(33, 128));
        c.run_until([&]() { return c.ev.reads.size() > static_cast<size_t>(kFillReads); },
                    200, "the second fill's first read");
        const int64_t R1 = c.ev.reads[static_cast<size_t>(kFillReads)];
        TCC_CHECK(R1 > S0 && R1 + kFillReads - 1 <= S0 + kDim,
                  "the second fill (from " << R1 << ") did not run inside tile 0's stream ("
                  << (S0 + 1) << ".." << (S0 + kDim) << ")");
        c.freeze(R1 + 2, 2);
        c.freeze(R1 + 5, 1);
        c.drain();
        check_table(c, {S0, S0 + kDim}, true, "freeze during the other slot's fill");
        c.check_tmem("freeze during the other slot's fill");
        after(hook, c);
    }
}

// A second (and third) TMMA dispatched so its fill's first read lands at every
// offset that leaves an idle gap of 0 .. DIM + 1 cycles between the runs. Each start obeys
// S = max(previous S + DIM, R + 8); with the gap 0 the start gate and the cadence bind on the
// same cycle, so the tile's fill ran while the previous tile streamed from the other slot and
// it starts on the first cycle its fill allows. The third tile reuses slot 0 the same way.
template <typename Dut>
void scenario_gap_sweep(AfterRun<Dut> hook = {}) {
    // Dispatch-to-first-read latency of an idle streamer, measured once: it fixes where a
    // dispatch lands a fill, which only steers the sweep's coverage; every assertion below
    // reads the fill's observed first read.
    int64_t lat = 0;
    {
        Cluster<Dut> c(0x5EE90000u);
        c.bring_up();
        const int64_t d = c.logical;
        c.schedule(d, tmma(40, 0));
        c.drain();
        lat = c.ev.reads.front() - d;
    }
    std::set<int64_t> gaps_seen;
    std::set<int64_t> gaps2_seen;
    int tight_in_stream = 0;
    for (int64_t g = 0; g <= kDim + 1; g++) {
        Cluster<Dut> c(0x5EE91000u + static_cast<uint32_t>(g));
        c.bring_up();
        c.schedule(c.logical, tmma(41, 8, false));
        c.run_until([&]() { return !c.ev.reads.empty(); }, 200, "tile 0's fill");
        const int64_t R0 = c.ev.reads.front();
        const int64_t S0 = R0 + kStartAfterFirstRead;
        // Aim tile 1's first read at S0 + 8 + g, so its start gate is S0 + 16 + g.
        const int64_t d1 = S0 + kDim + g - kStartAfterFirstRead - lat;
        REQUIRE(d1 > c.logical);
        c.schedule(d1, tmma(42, 24, true));
        c.run_until([&]() { return c.ev.reads.size() > static_cast<size_t>(kFillReads); },
                    400, "tile 1's fill");
        const int64_t R1 = c.ev.reads[static_cast<size_t>(kFillReads)];
        const int64_t S1 = std::max(S0 + kDim, R1 + kStartAfterFirstRead);
        // Tile 2 into slot 0, its fill aimed at the tightest lead behind tile 1.
        const int64_t d2 = S1 + kDim - kStartAfterFirstRead - lat;
        REQUIRE(d2 > c.logical);
        c.schedule(d2, tmma(43, 40, false));
        c.drain();
        REQUIRE(c.ev.reads.size() == static_cast<size_t>(3 * kFillReads));
        const int64_t R2 = c.ev.reads[static_cast<size_t>(2 * kFillReads)];
        const int64_t S2 = std::max(S1 + kDim, R2 + kStartAfterFirstRead);
        INFO("aimed gap " << g << ": R0 " << R0 << " R1 " << R1 << " R2 " << R2);
        check_table(c, {S0, S1, S2}, true, "gap sweep");
        TCC_CHECK(c.ev.take_slot == (std::vector<uint32_t>{0u, 1u, 0u}),
                  "the three tiles did not use slots 0, 1, 0");
        gaps_seen.insert(S1 - S0 - kDim);
        gaps2_seen.insert(S2 - S1 - kDim);
        if (S1 == R1 + kStartAfterFirstRead && R1 > S0 && R1 + kFillReads - 1 <= S0 + kDim) {
            tight_in_stream++;
        }
        if (S2 == R2 + kStartAfterFirstRead && R2 > S1 && R2 + kFillReads - 1 <= S1 + kDim) {
            tight_in_stream++;
        }
        c.check_tmem("gap sweep");
        after(hook, c);
    }
    for (int64_t g = 0; g <= kDim + 1; g++) {
        TCC_CHECK(gaps_seen.count(g) == 1, "no run of the sweep left an idle gap of " << g
                  << " cycles before tile 1");
    }
    TCC_CHECK(gaps2_seen.count(0) == 1, "tile 2 never abutted tile 1");
    TCC_CHECK(tight_in_stream > 0, "no tile started at the tightest lead with its fill "
              "inside the previous tile's stream");
}

// TMEMLD and TMEMZ between TMMAs move no beat across the array's port, so
// every tile after them still commits on its row 0. The TMEMLD's row is then accumulated
// into, so its payload and the following tile meet in one TMEM row.
template <typename Dut>
void scenario_moves_between_tiles(AfterRun<Dut> hook = {}) {
    Cluster<Dut> c(0x30E50001u);
    c.bring_up();
    const std::vector<Op> ops = {
        tmma(50, 100), tmemld(120, 37 * kRowBytes), tmma(51, 120, false),
        tmemz(105), tmma(52, 104, true), tmemld(140, 90 * kRowBytes),
        tmemld(141, 91 * kRowBytes), tmma(53, 136), tmma(54, 152),
    };
    for (const Op& op : ops) c.schedule(c.logical, op);
    c.drain();
    // Each tile's own table, from its take: beats, commit, exits, writes and completion.
    check_table(c, c.ev.takes, false, "TMMAs between moves");
    TCC_CHECK(c.ev.takes.size() == 5, "five TMMAs, " << c.ev.takes.size() << " taken");
    c.check_tmem("TMMAs between moves");
    after(hook, c);
}

// With four TMMAs queued, the fill for a slot's next tile is not decided before
// S + DIM of the tile streaming from it. The decide needs the committed read-port grant,
// released the cycle after the previous fill's last read, so the slot freed on S + DIM + 1
// is acquired then, the fill decided on S + DIM + 2 and its first read is on S + DIM + 3.
template <typename Dut>
void scenario_slot_hold(AfterRun<Dut> hook = {}) {
    Cluster<Dut> c(0x501D0001u);
    c.bring_up();
    for (int k = 0; k < 5; k++) c.schedule(c.logical, tmma(60 + k, static_cast<uint32_t>(16 * k)));
    c.drain();
    REQUIRE(c.ev.reads.size() == static_cast<size_t>(5 * kFillReads));
    const int64_t S0 = c.ev.reads.front() + kStartAfterFirstRead;
    std::vector<int64_t> starts;
    for (int k = 0; k < 5; k++) starts.push_back(S0 + kDim * k);
    check_table(c, starts, true, "slot hold");
    for (int k = 2; k < 5; k++) {
        const int64_t Rk = c.ev.reads[static_cast<size_t>(k * kFillReads)];
        const int64_t Sprev = starts[static_cast<size_t>(k - 2)];
        // Hold: decided no earlier than S + DIM + 1, so read no earlier than S + DIM + 2.
        TCC_CHECK(Rk >= Sprev + kDim + 2,
                  "fill " << k << " read slot " << (k % 2) << " at " << Rk << ", inside the "
                  "hold of the tile streaming from it (S " << Sprev << ", held through "
                  << (Sprev + kDim) << ")");
        TCC_CHECK(Rk == Sprev + kDim + 3,
                  "fill " << k << " first read at " << Rk << ", not S + DIM + 3 = "
                  << (Sprev + kDim + 3));
    }
    c.check_tmem("slot hold");
    after(hook, c);
}

// A tile whose base runs past the last TMEM row presents all DIM beats, the rows past the
// end are dropped, and the next tile's rows are not shifted; a base whose walk passes 0xFFF
// never aliases onto low rows. Run with and without a freeze across the clamped beats.
template <typename Dut>
void scenario_clamped_rows(AfterRun<Dut> hook = {}) {
    for (int frozen = 0; frozen < 2; frozen++) {
        Cluster<Dut> c(0xC1A50000u + static_cast<uint32_t>(frozen));
        c.bring_up();
        c.schedule(c.logical, tmma(70, kTmemRows - 8));
        c.schedule(c.logical, tmma(71, 0, true));
        c.schedule(c.logical, tmma(72, 0xFF8u));
        c.schedule(c.logical, tmma(73, 0, false));
        c.run_until([&]() { return !c.ev.reads.empty(); }, 200, "the first fill read");
        const int64_t S0 = c.ev.reads.front() + kStartAfterFirstRead;
        if (frozen != 0) {
            // Across tile 0's first clamped output row, and tile 2's commit.
            c.freeze(S0 + 1 + 8 + kArrayLat, 2);
            c.freeze(S0 + 2 * kDim + 2, 1);
        }
        c.drain();
        std::vector<int64_t> starts;
        for (int k = 0; k < 4; k++) starts.push_back(S0 + kDim * k);
        check_table(c, starts, true, "clamped rows");
        c.check_tmem("clamped rows");
        after(hook, c);
    }
}

// Mixed traffic under a random freeze storm: every TMMA keeps its table relative to its own
// take, completions stay one per op, and TMEM equals the oracle.
template <typename Dut>
void scenario_freeze_storm(AfterRun<Dut> hook = {}) {
    for (uint32_t trial = 0; trial < 4; trial++) {
        Cluster<Dut> c(0x570A0000u + trial);
        c.bring_up();
        std::mt19937 rng(0xABCD00u + trial);
        std::uniform_int_distribution<int> pct(0, 99);
        const int density = 15 + 10 * static_cast<int>(trial);
        c.freeze_fn = [&]() { return pct(rng) < density; };
        uint32_t next_tile = 80;
        int64_t at = c.logical;
        for (int k = 0; k < 14; k++) {
            const int pick = pct(rng);
            Op op;
            if (pick < 70) {
                op = tmma(next_tile++, static_cast<uint32_t>(pct(rng) * 5), pick % 2 == 0);
            } else if (pick < 85) {
                op = tmemld(static_cast<uint32_t>(pct(rng) * 5),
                            static_cast<uint32_t>(pct(rng) * 3) * kRowBytes);
            } else {
                op = tmemz(static_cast<uint32_t>(pct(rng) * 5));
            }
            c.schedule(at, op);
            at += pct(rng) % 24;
        }
        c.drain();
        INFO("storm trial " << trial);
        check_table(c, c.ev.takes, false, "freeze storm");
        c.check_tmem("freeze storm");
        after(hook, c);
    }
}

// Two back-to-back TMMAs into one TMEM half whose base rows differ by `d`. Tile n's row r is
// written on S + 10 + i and tile n + 1 reads the same row on S + 23 + (i - d), so for d of
// 13, 14 and 15 the read lands at or before the write. The spec places no restriction on the
// bases, so TMEM must equal the oracle for every d. Returns the mismatched rows.
template <typename Dut>
std::vector<uint32_t> base_distance_run(uint32_t d, bool hi) {
    Cluster<Dut> c(0xD15D0000u + d);
    c.bring_up();
    c.schedule(c.logical, tmma(90, 64, hi));
    c.schedule(c.logical, tmma(91, 64 + d, hi));
    c.drain();
    REQUIRE(c.ev.takes.size() == 2);
    TCC_CHECK(c.ev.takes[1] == c.ev.takes[0] + kDim, "the two tiles do not abut");
    return c.mismatched_rows();
}

}  // namespace tcc_tb
