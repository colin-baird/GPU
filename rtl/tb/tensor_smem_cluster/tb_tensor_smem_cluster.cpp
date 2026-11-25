// Directed scenario suite for rtl/core/tensor_smem_cluster.sv — ladder rung L1
// for the COMPOSITION, not for either half.
//
// WHAT THIS SUITE IS FOR, AND WHAT IT DELIBERATELY LEAVES ALONE. Both halves
// arrive here fully gated on their own: tensor_core_cluster has its L1/L2/L3
// rounds and smem_unit has its own suite, its mutation gate and its bound SVA.
// Everything below is therefore a claim that is FALSE OF EITHER HALF ALONE and
// only becomes stateable once the six §5.7 streamer signals are wires:
//
//   * The read-port grant actually excludes a SIMT load. At unit scope each
//     side asserted the other's half of that: tensor_stage proved it acquires
//     only against a free port, smem_unit proved a load head does not pop
//     inside a grant. Neither could show the two rules composing into one
//     exclusion, because neither had the other's signal to be excluded by.
//   * A busy read port delays the acquisition by EXACTLY the busy window, and
//     the fill — and therefore the op's completion — moves with it, undamaged.
//     smem_unit's suite drove the grant as stimulus and tensor_stage's drove the
//     busy predicate as stimulus; here each is the other's output.
//   * The banks answer the streamer with the row it asked for. Every earlier
//     tensor round was handed operand bytes by the harness one cycle after the
//     address; here the bytes come out of real storage, so the array's product
//     is a statement about the bank array, its row decode and its read pipeline
//     as well as about the array.
//   * The two bank ports are genuinely independent. A SHST drain and an engine
//     row write each run to completion inside a held stream grant without
//     disturbing the fill — the "WHY THE BANK PORT MUXES NEED NO ARBITRATION"
//     argument in smem_unit's header, which at unit scope was an assumption
//     about a driver that did not exist yet.
//
// THE REFERENCE IS THE SPEC AND THE FUNCTIONAL ORACLE, never the RTL: cycle
// relationships are derived from spec §5.7's occupancy (1 + n, the result first
// readable one cycle past it, the port held until the take) and §4.6.1's grant
// rules, and every value is checked against gpu_sim's own execute_tmma_tile /
// FunctionalTensorMemory through the address-keyed generator the L2 replays
// use.
//
// THE DELAY MEASUREMENTS ARE DIFFERENTIAL. The absolute cycle a fill's grant
// request appears on is tensor_stage's business and is pinned by its own
// rounds; what this suite pins is the DIFFERENCE a busy port makes. Each
// delayed-acquisition scenario runs the identical op twice — once against a
// free scratchpad and once with a hand-placed busy window — and requires the
// acquisition and the completion to move by exactly the window's length. That
// is a claim no reference model is needed for and that a composition which
// simply ignored the busy predicate would fail with a delta of zero.
//
// READ-DURING-WRITE IS NEVER VALUED. spec §5.7 grants no ordering between a
// write (SIMT or engine) and a concurrent read (SIMT or stream), and
// prim_ram_sdp's artifact-4 semantics leave the word UNDEFINED when a bank's
// read and write hit the same row in one cycle. Every concurrency scenario
// below therefore targets a bank row the concurrent fill does not read, which
// avoids the corner by construction rather than asserting an incidental answer
// in it.
#include "Vtensor_smem_cluster.h"
#include "Vtensor_smem_cluster___024root.h"
#include "verilated.h"

#include "catch.hpp"

#include "replay_support.h"
#include "stall_pin.h"

#include "gpu_sim/functional/alu.h"
#include "gpu_sim/functional/tensor_memory.h"

#include <array>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

// The cluster takes the §4.7 freeze as TC_STALL_REPL identical replicas --
// one per freeze-domain consumer, the array's dot-product units included (the RTL's
// FREEZE map). Every replica carries the same level and all must be driven.
template <>
struct rtl_replay::StallReplicas<Vtensor_smem_cluster> {
    static constexpr int kBits = rtl_replay::kTensorClusterStallReplicas;
};

namespace {

using rtl_replay::generated_byte;
using rtl_replay::generated_tile;
using rtl_replay::generated_tmemld_row;

// ---------------------------------------------------------------------------
// Geometry, restated from spec §4.6.1 / §5.7 rather than read from the DUT
// ---------------------------------------------------------------------------
constexpr int kLanes = 32;
constexpr int kBanks = 16;                 // smem_pkg::BANKS
constexpr int kPhases = kLanes / kBanks;   // smem_pkg::PHASES
constexpr uint32_t kRows = 512;            // shared_mem_size_words / banks
constexpr uint32_t kRowBytes = 64;         // one bank row
constexpr int kEntryWords = 66;            // ceil(2089 / 32)
constexpr int kRecW = 42;                  // {valid, row[8:0], data[31:0]}
constexpr int kRecRowLsb = 32;
constexpr int kRecRowW = 9;                // smem_pkg::BANK_ROW_W
constexpr int kRecValidBit = 41;
// One engine presentation is BANKS records: 16 x 42 b = 672 b = 21 words.
constexpr int kEngRecWords = 21;
constexpr int kTmemCols = 32;
constexpr uint32_t kTmemRows = 512;
constexpr unsigned kDim = gpu_sim::TENSOR_ARRAY_DIM;

// spec §5.7's shared_mem_bram_latency_cycles: an access occupies the unit for
// 1 + n cycles.
constexpr int64_t kBramLatency = 1;

// The service-cycle counts a scratchpad access takes, as smem_unit realizes
// spec §5.7's occupancy. Load and store differ: the read network carries a
// pipeline cut, so a load's routed words land one cycle behind the bank that
// presented them. A fast access spends one service cycle per LANE PHASE, an
// election costs two cycles, then two delivery ranks. Written once here so no
// scenario hand-solves one.
constexpr int64_t kFastLoadCycles = kPhases + 1;
constexpr int64_t slow_load_cycles(int64_t distinct_words) {
    return 2 * distinct_words + 3;
}
// The scratchpad's FIFO admission distance: an entry pushed at p is poppable at
// p + 2 and no earlier. The head is visible at p+1 (fifo_reg's registered head)
// and its routing verdict's sidecar slot is announced ready the cycle after
// that. Nothing pop-relative below moves with it.
constexpr int64_t kPushToPop = 2;

// The busy window an x0 access of n service cycles produces: it pops at t and
// the port reads busy across the whole occupancy, t+1 .. t+n+kBramLatency.
constexpr int64_t busy_window(int64_t n) { return n + kBramLatency; }
// A dest != 0 load instead holds the port until the take, and the earliest
// take is the cycle its result first presents, one past the occupancy. That is
// its shortest window; a longer one comes free by withholding.
constexpr int64_t held_min_window(int64_t n) { return busy_window(n) + 1; }

// The flat-vector convention: element `index` owns bits [index*width +: width]
// of the port, and Verilator hands anything wider than 64 bits over as an
// array of 32-bit words.
void set_field(uint32_t* words, int lo, int width, uint32_t value) {
    const uint32_t mask = width >= 32 ? 0xFFFFFFFFu : ((1u << width) - 1u);
    value &= mask;
    const int word = lo / 32;
    const int offset = lo % 32;
    words[word] = (words[word] & ~(mask << offset)) | (value << offset);
    if (offset + width > 32) {
        const int carried = offset + width - 32;
        const uint32_t hi_mask = (1u << carried) - 1u;
        words[word + 1] =
            (words[word + 1] & ~hi_mask) | ((value >> (32 - offset)) & hi_mask);
    }
}

// tensor_mem's TMEMRD grant-to-data depth (spec §7.1).
constexpr int kRdLatency = 2;

constexpr uint32_t kSeed = 0x5EED1234u;

using Row32 = std::array<uint32_t, kTmemCols>;

// A Catch2 failure that costs nothing on the passing path.
#define TSC_CHECK(cond, msg)           \
    do {                               \
        if (!(cond)) {                 \
            FAIL(msg);                 \
        }                              \
    } while (0)

// The scratchpad image: a pure function of the byte address, the same
// generator the functional oracle is fed from.
uint32_t scratch_word(uint32_t word_index) {
    uint32_t word = 0;
    for (uint32_t b = 0; b < 4; b++) {
        word |= static_cast<uint32_t>(generated_byte(kSeed, word_index * 4 + b))
                << (8 * b);
    }
    return word;
}

// tensor_pkg::tensor_cmd_t, field for field.
uint64_t pack_cmd(uint32_t op, uint32_t warp, uint32_t row, bool hi,
                  uint32_t a_base, uint32_t b_base) {
    return (static_cast<uint64_t>(op & 0x3u) << 46) |
           (static_cast<uint64_t>(warp & 0x7u) << 43) |
           (static_cast<uint64_t>(row & 0xFFFu) << 31) |
           (static_cast<uint64_t>(hi ? 1u : 0u) << 30) |
           (static_cast<uint64_t>(a_base & 0x7FFFu) << 15) |
           static_cast<uint64_t>(b_base & 0x7FFFu);
}

// ---------------------------------------------------------------------------
// One queued warp access (one smem_fifo_entry_t)
// ---------------------------------------------------------------------------
struct Access {
    bool is_load = true;
    uint32_t warp = 1;
    uint32_t dest = 1;
    uint32_t active_mask = 0xFFFFFFFFu;
    std::array<uint32_t, kLanes> addr{};
    std::array<uint32_t, kLanes> st_data{};
};

// A conflict-free stride-1 access starting at bank row `row`: consecutive words
// fall in consecutive banks (spec §5.7's word/bank mapping), so each LANE PHASE
// retires in one service cycle and the access spans bank rows `row` and
// `row + 1` — one per phase.
Access row_access(bool is_load, uint32_t row, uint32_t dest, bool store_seed) {
    Access a;
    a.is_load = is_load;
    a.dest = dest;
    a.warp = 3;
    for (int i = 0; i < kLanes; i++) {
        const uint32_t word = row * kBanks + static_cast<uint32_t>(i);
        a.addr[static_cast<size_t>(i)] = word << 2;
        a.st_data[static_cast<size_t>(i)] =
            store_seed ? (0xA5000000u | (row << 8) | static_cast<uint32_t>(i))
                       : 0u;
    }
    return a;
}

// An access of EXACTLY d distinct words: d active lanes carrying d distinct
// words that all map to one bank. The mapping is routable (every lane shares a
// bank, so every bit forces) but not row-uniform, so for d >= 2 it takes the
// word-serial path and retires one distinct word per election; d == 1 is a
// single lane, which routes bijectively and takes the fast path. Lanes beyond d
// are inactive, which spec §2.6 excludes from the residual entirely.
Access degree_access(bool is_load, uint32_t d, uint32_t bank, uint32_t dest) {
    Access a;
    a.is_load = is_load;
    a.dest = dest;
    a.warp = 2;
    a.active_mask = (d >= 32u) ? 0xFFFFFFFFu : ((1u << d) - 1u);
    for (int i = 0; i < kLanes; i++) {
        const uint32_t row = static_cast<uint32_t>(i) % kRows;
        const uint32_t word = row * kBanks + bank;
        a.addr[static_cast<size_t>(i)] = word << 2;
    }
    return a;
}

// ---------------------------------------------------------------------------
// The harness
// ---------------------------------------------------------------------------
class Cluster {
public:
    Vtensor_smem_cluster dut;
    int64_t cycle = 0;

    Cluster() {
        idle_inputs();
        rtl_replay::drive_stall(dut, false);
        dut.rst_n = 0;
        dut.clk = 0;
        dut.eval();
        for (int i = 0; i < 4; i++) edge();
        dut.rst_n = 1;
        dut.eval();
        cycle = 0;
    }

    // ---- observation, valid at the low clock phase ------------------------
    bool req() const { return dut.smem_req != 0; }
    bool acquire() const {
        return dut.rootp->tensor_smem_cluster__DOT__smem_acquire != 0;
    }
    bool owned() const {
        return dut.rootp->tensor_smem_cluster__DOT__smem_owned_q != 0;
    }
    bool port_busy() const {
        return dut.rootp->tensor_smem_cluster__DOT__smem_port_busy_q != 0;
    }
    bool comp_valid() const { return dut.comp_valid != 0; }
    bool wb_valid() const { return dut.wb_valid_q != 0; }
    bool eng_busy() const { return dut.eng_wr_port_busy_q != 0; }
    bool quiescent() const { return dut.store_path_quiescent_q != 0; }
    uint32_t fifo_size() const { return static_cast<uint32_t>(dut.fifo_size_q); }
    uint32_t wb_lane(int lane) const {
        return static_cast<uint32_t>(dut.wb_data_q[lane]);
    }

    // ---- one cycle, split so a scenario can read the outputs DURING it -----
    void present() {
        dut.clk = 0;
        dut.eval();
        // The composed exclusion, checked on every cycle of every scenario: a
        // held read-port grant and an in-flight SIMT load can never coexist.
        // Each half asserts one direction of it; only here are both wires
        // present at once, and this is the one place the pair can be seen to
        // close.
        TSC_CHECK(!(owned() && port_busy()),
                  "cycle " << cycle << ": the streamer held the read ports "
                  "while a SIMT load was in flight");
    }

    void advance() {
        dut.clk = 1;
        dut.eval();
        cycle++;
    }

    void step() {
        present();
        advance();
    }

    void idle(int cycles) {
        for (int i = 0; i < cycles; i++) {
            idle_inputs();
            step();
        }
    }

    // Runs idle cycles until `pred` holds at the low phase, returning the
    // cycle it first held on. Fails rather than hanging.
    int64_t run_until(const std::function<bool()>& pred, int max_cycles,
                      const char* what) {
        for (int i = 0; i < max_cycles; i++) {
            idle_inputs();
            present();
            if (pred()) return cycle;
            advance();
        }
        TSC_CHECK(false, "timed out after " << max_cycles << " cycles waiting "
                         "for " << what);
        return -1;
    }

    // Runs idle cycles until the harness clock reaches `target`.
    void run_to(int64_t target) {
        TSC_CHECK(cycle <= target,
                  "cycle " << cycle << " has already passed target " << target);
        while (cycle < target) idle(1);
    }

    void idle_inputs() {
        dut.disp_valid_q = 0;
        dut.disp_cmd_q = 0;
        dut.rd_valid_q = 0;
        dut.rd_row_q = 0;
        dut.zero_start = 0;
        dut.fifo_push = 0;
        for (int i = 0; i < kEntryWords; i++) dut.fifo_entry[i] = 0;
        dut.wb_take = 0;
        dut.eng_cl_en = 0;
        for (int i = 0; i < kEngRecWords; i++) dut.eng_cl_rec[i] = 0;
        dut.eng_cl_mode = 0;
        dut.eng_cl_value = 0;
        dut.eng_owned_q = 0;
        dut.eng_acquire = 0;
    }

    // ---- stimulus helpers --------------------------------------------------
    void dispatch(uint64_t cmd) {
        idle_inputs();
        dut.disp_valid_q = 1;
        dut.disp_cmd_q = cmd;
        present();
        TSC_CHECK(dut.full_q == 0, "dispatched into a full command queue");
        advance();
    }

    void push(const Access& access) {
        idle_inputs();
        dut.fifo_push = 1;
        drive_entry(access);
        present();
        TSC_CHECK(dut.fifo_full_q == 0, "pushed into a full SIMT queue");
        advance();
    }

    void take() {
        idle_inputs();
        dut.wb_take = 1;
        present();
        TSC_CHECK(wb_valid(), "took a writeback that was not presented");
        advance();
    }

    // Every bank row loaded with the address-keyed pattern the oracle reads,
    // through the copy engine's write edge and its grant protocol.
    void preload() {
        idle_inputs();
        dut.eng_acquire = 1;
        present();
        TSC_CHECK(!eng_busy(), "acquired a busy write port");
        advance();
        for (uint32_t row = 0; row < kRows; row++) {
            write_row(row, [&](uint32_t word) { return scratch_word(word); });
        }
        idle(1);
    }

    // One engine row write under a committed grant the caller already holds,
    // through the scratchpad's write-network client edge: one record per
    // source slot, identity-routed (all-XOR with a zero value vector), so slot
    // b lands in bank b.
    template <typename Fn>
    void write_row(uint32_t row, Fn word_of) {
        idle_inputs();
        dut.eng_owned_q = 1;
        dut.eng_cl_en = 1;
        dut.eng_cl_mode = 0;
        dut.eng_cl_value = 0;
        for (int b = 0; b < kBanks; b++) {
            const int base = b * kRecW;
            set_field(&dut.eng_cl_rec[0], base, 32,
                      word_of(row * kBanks + static_cast<uint32_t>(b)));
            set_field(&dut.eng_cl_rec[0], base + kRecRowLsb, kRecRowW, row);
            set_field(&dut.eng_cl_rec[0], base + kRecValidBit, 1, 1u);
        }
        step();
    }

    // The §6.6 TMEM zero sweep, run to completion while the pipe is idle.
    void zero_tmem() {
        idle_inputs();
        dut.zero_start = 1;
        step();
        run_until([&]() { return dut.zero_busy_q == 0; }, 4000,
                  "the TMEM zero sweep to finish");
        idle(2);
    }

    // One TMEMRD, presented into a quiesced pipe. A grant at L presents its row
    // during L + kRdLatency.
    Row32 read_tmem(uint32_t row) {
        idle_inputs();
        dut.rd_valid_q = 1;
        dut.rd_row_q = static_cast<uint16_t>(row & 0xFFFu);
        present();
        TSC_CHECK(dut.rd_stall == 0,
                  "TMEMRD row " << row << " was denied in a quiesced pipe");
        advance();
        for (int i = 0; i < kRdLatency - 1; i++) idle(1);
        idle_inputs();
        present();
        TSC_CHECK(dut.rd_data_valid_q != 0,
                  "TMEMRD row " << row << " presented no data at L+"
                  << kRdLatency);
        Row32 got{};
        for (int c = 0; c < kTmemCols; c++) got[c] = dut.rd_data_q[c];
        advance();
        return got;
    }

    // Reads two consecutive scratchpad bank rows back through the SIMT load
    // path: a stride-1 access spans all BANKS banks at one row per LANE PHASE,
    // so one service cycle per phase retires every lane.
    std::array<uint32_t, kLanes> read_smem_row(uint32_t row) {
        push(row_access(true, row, 6u, false));
        run_until([&]() { return wb_valid(); }, 64, "the readback result");
        std::array<uint32_t, kLanes> got{};
        for (int i = 0; i < kLanes; i++) got[static_cast<size_t>(i)] = wb_lane(i);
        take();
        idle(2);
        return got;
    }

    void drive_entry(const Access& access) {
        uint32_t words[kEntryWords];
        for (int i = 0; i < kEntryWords; i++) words[i] = 0;
        for (int i = 0; i < kLanes; i++) {
            words[i] = access.st_data[static_cast<size_t>(i)];
            words[kLanes + i] = access.addr[static_cast<size_t>(i)];
        }
        words[64] = access.active_mask;
        words[65] = (access.is_load ? 1u : 0u) | ((access.dest & 0x1Fu) << 1) |
                    ((access.warp & 0x7u) << 6);
        for (int i = 0; i < kEntryWords; i++) dut.fifo_entry[i] = words[i];
    }

private:
    void edge() {
        dut.clk = 0;
        dut.eval();
        dut.clk = 1;
        dut.eval();
    }
};

// ---------------------------------------------------------------------------
// One TMMA, and the TMEM image it must produce
// ---------------------------------------------------------------------------
struct Tmma {
    uint32_t warp = 4;
    uint32_t row = 100;
    bool hi = false;
    uint32_t a_base = 8 * kRowBytes;    // bank rows 8..11
    uint32_t b_base = 20 * kRowBytes;   // bank rows 20..23

    uint64_t cmd() const {
        return pack_cmd(0u, warp, row, hi, a_base, b_base);
    }

    // The bank rows its staging fill reads: spec §4.6.1 pins every operand
    // base to a bank row, and a 16x16 INT8 tile is 256 B, so it spans
    // 256 / kRowBytes of them — the B tile first, then the A tile.
    std::vector<uint32_t> fill_rows() const {
        constexpr uint32_t kPerTile = 256u / kRowBytes;
        std::vector<uint32_t> rows;
        for (uint32_t i = 0; i < kPerTile; i++) {
            rows.push_back(b_base / kRowBytes + i);
        }
        for (uint32_t i = 0; i < kPerTile; i++) {
            rows.push_back(a_base / kRowBytes + i);
        }
        return rows;
    }

    // The TMEM image after this tile accumulates into an all-zero memory.
    gpu_sim::FunctionalTensorMemory expect() const {
        gpu_sim::FunctionalTensorMemory ref(kTmemRows);
        const auto product = gpu_sim::execute_tmma_tile(
            generated_tile(kSeed, a_base), generated_tile(kSeed, b_base));
        for (uint32_t k = 0; k < kDim; k++) {
            ref.accumulate_half(row + k, hi, product[k].data());
        }
        return ref;
    }
};

std::string hex_row(const Row32& row) {
    std::string out;
    static const char* digits = "0123456789abcdef";
    for (int c = 0; c < kTmemCols; c++) {
        if (c != 0) out.push_back(',');
        for (int shift = 28; shift >= 0; shift -= 4) {
            out.push_back(digits[(row[static_cast<size_t>(c)] >> shift) & 0xFu]);
        }
    }
    return out;
}

// Reads back every row a tile wrote plus two never-written controls, which is
// what makes "the tile matches" a statement about the fill rather than about
// the readback path.
void check_tile_image(Cluster& c, const Tmma& tmma) {
    gpu_sim::FunctionalTensorMemory ref = tmma.expect();
    for (uint32_t k = 0; k < kDim; k++) {
        const uint32_t row = tmma.row + k;
        const Row32 got = c.read_tmem(row);
        const Row32 want = ref.read_row(row);
        TSC_CHECK(got == want, "TMEM row " << row << " is " << hex_row(got)
                               << ", not " << hex_row(want));
    }
    for (uint32_t row : {0u, kTmemRows - 1}) {
        const Row32 got = c.read_tmem(row);
        const Row32 want = ref.read_row(row);
        TSC_CHECK(got == want,
                  "untouched TMEM row " << row << " is " << hex_row(got)
                  << ", not " << hex_row(want));
    }
}

// Brings a fresh cluster to the state every scenario starts from: reset,
// TMEM swept to zero, scratchpad loaded with the seeded pattern.
void bring_up(Cluster& c) {
    c.idle(2);
    c.zero_tmem();
    c.preload();
    c.idle(4);
}

// Runs one TMMA against a free scratchpad and reports the two cycles the
// delayed-acquisition scenarios measure their delta from.
struct FreeRun {
    int64_t request = 0;
    int64_t acquire = 0;
    int64_t completion = 0;
};

FreeRun run_free(Cluster& c, const Tmma& tmma) {
    FreeRun run;
    c.dispatch(tmma.cmd());
    run.request = c.run_until([&]() { return c.req(); }, 200,
                              "the fill's grant request");
    // Nothing holds the read ports, so §5.7's grant rule fires on the request
    // cycle itself: the acquisition is not a cycle behind the request.
    TSC_CHECK(c.acquire(),
              "cycle " << run.request << ": the grant was not acquired on the "
              "request cycle against a free read port");
    run.acquire = run.request;
    run.completion = c.run_until([&]() { return c.comp_valid(); }, 400,
                                 "the tile's completion");
    return run;
}

}  // namespace

// ===========================================================================
// Reset
// ===========================================================================
TEST_CASE("TensorSmemCluster: post-reset idle on both halves",
          "[rtl][tensor_smem_cluster]") {
    Cluster c;
    for (int i = 0; i < 8; i++) {
        c.idle_inputs();
        c.present();
        TSC_CHECK(c.dut.full_q == 0, "reset: full_q set");
        TSC_CHECK(c.dut.size_q == 0, "reset: size_q non-zero");
        TSC_CHECK(c.dut.pushes_q == 0, "reset: pushes_q non-zero");
        TSC_CHECK(c.dut.drain_parity_valid_q == 0,
                  "reset: drain_parity_valid_q set");
        TSC_CHECK(c.dut.rd_data_valid_q == 0, "reset: rd_data_valid_q set");
        TSC_CHECK(c.dut.zero_busy_q == 0, "reset: zero_busy_q set");
        TSC_CHECK(c.dut.rd_stall == 0, "reset: rd_stall set");
        TSC_CHECK(!c.req(), "reset: smem_req asserted");
        TSC_CHECK(!c.acquire(), "reset: the grant was acquired while idle");
        TSC_CHECK(!c.owned(), "reset: the read-port grant is held");
        TSC_CHECK(!c.comp_valid(), "reset: a completion fired while idle");
        TSC_CHECK(c.dut.fifo_full_q == 0, "reset: fifo_full_q set");
        TSC_CHECK(c.fifo_size() == 0, "reset: fifo_size_q non-zero");
        TSC_CHECK(!c.wb_valid(), "reset: wb_valid_q set");
        TSC_CHECK(!c.port_busy(), "reset: strm_port_busy_q set");
        TSC_CHECK(!c.eng_busy(), "reset: eng_wr_port_busy_q set");
        TSC_CHECK(c.quiescent(), "reset: store_path_quiescent_q clear");
        c.advance();
    }
    REQUIRE(c.cycle == 8);
}

// ===========================================================================
// The operand path through real banks
// ===========================================================================

// A TMMA's product is a statement about the whole read path once the banks are
// real: the swizzled tile the array multiplies is whatever the scratchpad
// returned for the addresses the streamer presented, at the cycles it
// presented them.
TEST_CASE("TensorSmemCluster: a tile's operands come out of the real banks",
          "[rtl][tensor_smem_cluster]") {
    Cluster c;
    bring_up(c);
    const Tmma tmma;
    const FreeRun run = run_free(c, tmma);
    REQUIRE(run.completion > run.acquire);
    c.idle(8);
    check_tile_image(c, tmma);
}

// A TMEMLD's burst is a single linear bank-row read (no §2.2 swizzle), so its
// destination row is the preloaded row verbatim -- the narrowest possible
// statement that the streamer's address reached the right bank row and that
// the row came back whole.
TEST_CASE("TensorSmemCluster: a TMEMLD burst returns the preloaded row",
          "[rtl][tensor_smem_cluster]") {
    Cluster c;
    bring_up(c);
    const uint32_t dest_row = 40;
    const uint32_t base = 33 * kRowBytes;
    c.dispatch(pack_cmd(1u, 5u, dest_row, false, base, 0u));
    c.run_until([&]() { return c.comp_valid(); }, 400,
                "the TMEMLD's completion");
    c.idle(8);
    const Row32 got = c.read_tmem(dest_row);
    const Row32 want = generated_tmemld_row(kSeed, base);
    TSC_CHECK(got == want, "the TMEMLD row is " << hex_row(got) << ", not "
                           << hex_row(want));
}

// ===========================================================================
// The grant excludes a SIMT load, and releasing it admits one
// ===========================================================================
TEST_CASE("TensorSmemCluster: a SHLD queued inside a fill waits for the release",
          "[rtl][tensor_smem_cluster]") {
    Cluster c;
    bring_up(c);
    const Tmma tmma;
    c.dispatch(tmma.cmd());
    c.run_until([&]() { return c.owned(); }, 200, "the committed grant");

    // Queued while the streamer holds the read ports. Admission takes two
    // cycles (registered head, then the verdict sidecar's ready bit), and the
    // grant outlives that by far, so what holds this entry back is the grant
    // and nothing else.
    const uint32_t probe_row = 200;   // outside tmma.fill_rows()
    c.push(row_access(true, probe_row, 8u, false));

    int64_t release_low = -1;
    for (int i = 0; i < 200; i++) {
        c.idle_inputs();
        c.present();
        if (!c.owned()) {
            release_low = c.cycle;
            c.advance();
            break;
        }
        TSC_CHECK(!c.port_busy(),
                  "cycle " << c.cycle << ": the queued SHLD popped inside the "
                  "stream grant");
        TSC_CHECK(c.fifo_size() == 1u,
                  "cycle " << c.cycle << ": the blocked entry left the queue");
        TSC_CHECK(!c.quiescent(),
                  "cycle " << c.cycle << ": a queued entry must not read as a "
                  "quiescent store path");
        c.advance();
    }
    TSC_CHECK(release_low >= 0, "the stream grant was never released");

    // The pop gate is `!(owned || acquire)`, so the first cycle the grant
    // reads clear is the pop cycle, and the occupancy it starts is first
    // visible on the port-busy predicate one cycle later.
    c.idle_inputs();
    c.present();
    TSC_CHECK(c.port_busy(),
              "the SHLD did not start on the cycle after the grant cleared "
              "(pop at " << release_low << ", busy expected at "
              << (release_low + 1) << ")");
    c.advance();

    c.run_until([&]() { return c.wb_valid(); }, 64, "the SHLD's result");
    for (int i = 0; i < kLanes; i++) {
        const uint32_t want = scratch_word(probe_row * kBanks +
                                           static_cast<uint32_t>(i));
        TSC_CHECK(c.wb_lane(i) == want,
                  "the blocked SHLD's lane " << i << " read the wrong word");
    }
    c.take();

    c.run_until([&]() { return c.comp_valid(); }, 400, "the tile's completion");
    c.idle(8);
    check_tile_image(c, tmma);
}

// ===========================================================================
// A busy read port delays the acquisition by exactly the busy window
// ===========================================================================
namespace {

// `held` picks which of spec §5.7's two ways of holding the read port produces
// the window: the drain occupancy of an x0 SHLD (which frees the port at the
// end of 1 + d), or a dest != 0 SHLD whose drained result is withheld from the
// arbiter (which holds the port past the drain until the take).
void delayed_acquisition_case(bool held, int64_t window) {
    const Tmma tmma;

    // Which windows each arm can carry.
    //
    // The HELD arm withholds a fast load's result from the arbiter, so it
    // carries any window from the one its own occupancy already produces
    // upward — the hold is free-running.
    //
    // The x0 arm has no hold: its window IS its drain, so only the windows the
    // slow-load formula produces are representable, and they step by two
    // because each election takes two cycles. The distinct-word count is
    // recovered from the window here and checked back against the formula, so
    // the schedule lives in exactly one place.
    uint32_t words = 1;
    if (held) {
        REQUIRE(window >= held_min_window(kFastLoadCycles));
    } else {
        REQUIRE(window >= busy_window(slow_load_cycles(2)));
        words = static_cast<uint32_t>(
            (window - busy_window(slow_load_cycles(0))) / 2);
        REQUIRE(busy_window(slow_load_cycles(words)) == window);
    }

    // The free run fixes the two OFFSETS the delayed run measures its delta
    // from: how long after the dispatch the fill asks for the port, and how
    // long after it the tile completes. Nothing on the SIMT edge is visible to
    // the tensor half before the acquisition, so both runs put the request on
    // the same offset.
    int64_t req_offset = 0;
    int64_t comp_offset = 0;
    {
        Cluster c;
        bring_up(c);
        const int64_t dispatched = c.cycle;
        const FreeRun run = run_free(c, tmma);
        req_offset = run.request - dispatched;
        comp_offset = run.completion - dispatched;
        c.idle(8);
        check_tile_image(c, tmma);
    }

    Cluster c;
    bring_up(c);

    // The whole schedule, laid out before anything is driven. spec §5.7's
    // schedule shape: a pop at t is busy across t+1 .. t+n+1; a dest != 0 SHLD
    // presents its result at t+n+2 and HOLDS the port until the take; an x0
    // SHLD frees it at the end of the occupancy. Popping at request-1 puts the
    // busy window's first cycle exactly on the request cycle either way, and
    // the window's LENGTH is then carried by the drain (x0, `words` distinct
    // words) or by withholding the result (dest != 0).
    const int64_t dispatch_cycle = c.cycle + 8;
    const int64_t request = dispatch_cycle + req_offset;
    const int64_t last_busy = request + window - 1;
    const int64_t pop = request - 1;
    const int64_t push_cycle = pop - kPushToPop;
    const Access access = degree_access(true, words, 12u, held ? 9u : 0u);
    const int64_t take_cycle = held ? last_busy : -1;
    if (held) {
        // The result is first presentable at t+n+2 and is withheld from there
        // to the take, which is what carries a window longer than the drain.
        REQUIRE(pop + held_min_window(kFastLoadCycles) <= take_cycle);
    }
    REQUIRE(push_cycle > c.cycle);

    for (int64_t t = c.cycle; t <= last_busy; t++) {
        c.idle_inputs();
        if (t == push_cycle) {
            c.dut.fifo_push = 1;
            c.drive_entry(access);
        }
        if (t == dispatch_cycle) {
            c.dut.disp_valid_q = 1;
            c.dut.disp_cmd_q = tmma.cmd();
        }
        if (t == take_cycle) c.dut.wb_take = 1;
        c.present();
        TSC_CHECK(c.cycle == t, "the harness clock drifted off the schedule");
        if (t >= request) {
            // Every cycle of the window: the fill asks and is refused, and the
            // reason it is refused is the DUT's own busy predicate.
            TSC_CHECK(c.req(),
                      "cycle " << t << ": the fill stopped asking for the port "
                      "while it was busy");
            TSC_CHECK(c.port_busy(),
                      "cycle " << t << ": the read port was not busy across the "
                      "window the scenario placed");
            TSC_CHECK(!c.acquire(),
                      "cycle " << t << ": the grant was acquired against a busy "
                      "read port");
            TSC_CHECK(!c.owned(), "cycle " << t << ": the grant was already held");
        }
        if (t == take_cycle) {
            TSC_CHECK(c.wb_valid(),
                      "cycle " << t << ": the withheld result was not "
                      "presented for its take");
        }
        c.advance();
    }

    // And on the first cycle the port is free it fires, exactly `window`
    // cycles late.
    c.idle_inputs();
    c.present();
    TSC_CHECK(!c.port_busy(),
              "cycle " << c.cycle << ": the port stayed busy past the window");
    TSC_CHECK(c.acquire(),
              "cycle " << c.cycle << ": the grant was not acquired on the "
              "first free cycle (expected " << (request + window) << ")");
    TSC_CHECK(c.cycle == request + window,
              "the acquisition moved by " << (c.cycle - request)
              << " cycles, not the " << window << " the busy window lasted");
    c.advance();

    const int64_t completion = c.run_until([&]() { return c.comp_valid(); }, 400,
                                           "the delayed tile's completion");
    TSC_CHECK(completion == dispatch_cycle + comp_offset + window,
              "the completion moved by "
              << (completion - dispatch_cycle - comp_offset)
              << " cycles, not the " << window << " the acquisition did");

    // The fill that ran behind the delay is the same fill.
    c.idle(8);
    check_tile_image(c, tmma);
}

}  // namespace

TEST_CASE("TensorSmemCluster: an in-flight SHLD defers the acquisition",
          "[rtl][tensor_smem_cluster]") {
    // The two windows a word-serial drain can produce here: its shortest (two
    // distinct words, the fewest that leave the fast path) and a longer one.
    // Both are derived from the schedule rather than written as constants,
    // because a slow load's occupancy steps by two.
    delayed_acquisition_case(false, busy_window(slow_load_cycles(2)));
    delayed_acquisition_case(false, busy_window(slow_load_cycles(5)));
}

TEST_CASE("TensorSmemCluster: a withheld SHLD result defers the acquisition",
          "[rtl][tensor_smem_cluster]") {
    delayed_acquisition_case(true, held_min_window(kFastLoadCycles));
    delayed_acquisition_case(true, held_min_window(kFastLoadCycles) + 7);
}

// ===========================================================================
// The two bank ports are independent
// ===========================================================================

// A SHST's pop gate is the ENGINE's grant, not the streamer's, so a store
// drains on the WRITE ports straight through a held stream grant. The store
// targets bank rows the fill does not read, so no bank sees a read and a write
// at the same row in one cycle -- the read-during-write corner spec §5.7 leaves
// undefined is avoided by construction rather than valued.
TEST_CASE("TensorSmemCluster: a SHST drains inside a held stream grant",
          "[rtl][tensor_smem_cluster]") {
    Cluster c;
    bring_up(c);
    const Tmma tmma;
    // A stride-1 store spans store_row and store_row + 1 -- both must miss the
    // fill.
    const uint32_t store_row = 200;
    for (uint32_t row : tmma.fill_rows()) {
        REQUIRE(row != store_row);
        REQUIRE(row != store_row + 1u);
    }

    c.dispatch(tmma.cmd());
    c.run_until([&]() { return c.owned(); }, 200, "the committed grant");
    const Access store = row_access(false, store_row, 0u, true);
    c.push(store);

    int64_t overlap = 0;
    for (int i = 0; i < 200; i++) {
        c.idle_inputs();
        c.present();
        if (c.owned() && c.eng_busy()) overlap++;
        const bool still_owned = c.owned();
        c.advance();
        if (!still_owned) break;
    }
    TSC_CHECK(overlap > 0,
              "the SHST never drained while the stream grant was held, so the "
              "dual-port concurrency claim was not reached");

    c.run_until([&]() { return c.comp_valid(); }, 400, "the tile's completion");
    c.idle(8);

    // Both survived: the tile the array multiplied, and the row the store
    // wrote underneath it.
    check_tile_image(c, tmma);
    const std::array<uint32_t, kLanes> back = c.read_smem_row(store_row);
    for (int i = 0; i < kLanes; i++) {
        TSC_CHECK(back[static_cast<size_t>(i)] ==
                      store.st_data[static_cast<size_t>(i)],
                  "the concurrent SHST's lane " << i << " did not land");
    }
}

// The copy engine's write port is the same story with the roles swapped: a row
// write lands inside a held stream grant, on a row the fill does not read.
TEST_CASE("TensorSmemCluster: an engine row write lands inside a fill window",
          "[rtl][tensor_smem_cluster]") {
    Cluster c;
    bring_up(c);
    const Tmma tmma;
    // The read-back spans engine_row and engine_row + 1 -- both must miss the
    // fill.
    const uint32_t engine_row = 210;
    for (uint32_t row : tmma.fill_rows()) {
        REQUIRE(row != engine_row);
        REQUIRE(row != engine_row + 1u);
    }

    c.dispatch(tmma.cmd());
    c.run_until([&]() { return c.owned(); }, 200, "the committed grant");

    c.idle_inputs();
    c.dut.eng_acquire = 1;
    c.present();
    TSC_CHECK(!c.eng_busy(), "acquired a busy write port");
    TSC_CHECK(c.owned(), "the stream grant lapsed before the engine write");
    c.advance();
    c.write_row(engine_row, [](uint32_t word) { return word ^ 0xDEADBEEFu; });
    c.idle_inputs();
    c.present();
    TSC_CHECK(c.owned(),
              "the stream grant did not survive a concurrent engine write");
    c.advance();

    c.run_until([&]() { return c.comp_valid(); }, 400, "the tile's completion");
    c.idle(8);

    check_tile_image(c, tmma);
    // The engine's unit of work is ONE aligned bank row, which is one LANE
    // PHASE's worth of the read-back: lanes below BANKS carry the written row,
    // and the phase above it still carries the preloaded pattern -- a write
    // that spilled past its own row would show up there.
    const std::array<uint32_t, kLanes> back = c.read_smem_row(engine_row);
    for (int i = 0; i < kLanes; i++) {
        const uint32_t word = engine_row * kBanks + static_cast<uint32_t>(i);
        const uint32_t want =
            (i < kBanks) ? (word ^ 0xDEADBEEFu) : scratch_word(word);
        TSC_CHECK(back[static_cast<size_t>(i)] == want,
                  "the concurrent engine write's lane " << i
                  << " did not land");
    }
}
