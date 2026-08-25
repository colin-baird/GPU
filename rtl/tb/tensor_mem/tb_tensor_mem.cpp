// tb_tensor_mem — L1 verification of the Tensor Memory unit (spec §7.1).
//
// Oracle: the sim's FunctionalTensorMemory — the architectural TMEM semantics
// (wrapping INT32 accumulate, full-row overwrite, out-of-range clamp: writes
// dropped, reads zero). Timing reference: the pinned RMW datapath of §4.6.1 —
// an accumulate beat's TMEM write is presented, and its completion fires,
// exactly TMEM_RMW_PIPE = 3 accepted cycles later; a granted TMEMRD returns
// data exactly 2 accepted cycles later.
//
// Method: the harness drives one logical cycle at a time. Stalled cycles are
// injected transparently (the same input bundle is re-driven until accepted,
// which is the producer-freeze half of the contract the bound SVA assumes),
// and every accepted cycle's registered outputs are checked against the
// reference model's own schedule — commits, read data, and, at the end of a
// test, the full 512-row memory image read back through the TMEMRD port.
//
// Driver contract honored throughout (SVA assumptions in
// rtl/formal/tensor_mem_sva.sv): no overwrite while an RMW is in flight, no
// traffic during the zero sweep, no TMEMRD of a row with a write in flight
// (its value would be a same-address read-during-write, UNDEFINED on the
// target M10K), and a denied TMEMRD request is held stable and retried.
#include "catch.hpp"

#include "Vtensor_mem.h"
#include "verilated.h"

#include "stall_pin.h"

#include "gpu_sim/functional/tensor_memory.h"
#include "gpu_sim/types.h"

#include <array>
#include <cstdint>
#include <cstdlib>
#include <map>
#include <random>
#include <set>
#include <vector>

// tensor_mem takes the §4.7 freeze as two replicas of one level, one per
// half of its state; every replica carries the same level and both must be
// driven.
template <>
struct rtl_replay::StallReplicas<Vtensor_mem> {
    static constexpr int kBits = rtl_replay::kTensorMemStallReplicas;
};

namespace {

// Mirrors tensor_pkg::TMEM_ROWS / TMEM_COLS / TMEM_RMW_PIPE.
constexpr uint32_t kRows = 512;
constexpr int kCols = static_cast<int>(gpu_sim::TMEM_BANKS); // 32
constexpr int kHalf = kCols / 2;                             // 16
constexpr int kRmwPipe = 3;
constexpr int kRdLatency = 2;
constexpr int kSweepCycles = static_cast<int>(kRows / 2);

using Row32 = std::array<uint32_t, 32>;
using Half16 = std::array<int32_t, 16>;

struct In {
    bool acc_valid = false;
    uint32_t acc_row = 0;
    bool acc_half = false;
    bool acc_last = false;
    Half16 acc_data{};

    bool ovw_valid = false;
    uint32_t ovw_row = 0;
    Row32 ovw_data{};

    bool rd_valid = false;
    uint32_t rd_row = 0;

    bool zero_start = false;
};

struct Out {
    bool rd_stall = false;      // combinational, sampled during the cycle
    bool rd_data_valid = false; // registered, observed during the NEXT cycle
    Row32 rd_data{};
    bool acc_commit_valid = false;
    bool acc_commit_last = false;
    bool ovw_commit_valid = false;
    bool zero_busy = false;
};

uint32_t seed_from_env() {
    const char* env = std::getenv("RTL_TB_SEED");
    return env != nullptr ? static_cast<uint32_t>(std::atoi(env)) : uint32_t{0x7EA5};
}

// The harness: DUT + reference model + the schedule bookkeeping that turns the
// pinned port timing into per-cycle expectations.
struct TmemTb {
    Vtensor_mem dut;
    gpu_sim::FunctionalTensorMemory ref{kRows};
    std::mt19937 stall_rng{0xBEEF};
    double stall_prob = 0.0;

    // Logical (accepted) cycle count since reset release. Outputs returned by
    // cycle() are the ones visible DURING logical cycle `lc` after it advances.
    uint64_t lc = 0;

    std::map<uint64_t, bool> exp_acc_commit;   // lc -> last flag
    std::set<uint64_t> exp_ovw_commit;         // lc
    std::map<uint64_t, Row32> exp_rd;          // lc -> data
    std::multimap<uint64_t, uint32_t> free_at; // lc -> row that becomes readable
    std::multiset<uint32_t> busy_rows;         // rows with a write in flight

    TmemTb() {
        dut.rst_n = 0;
        rtl_replay::drive_stall(dut, false);
        drive(In{});
        raw_tick();
        raw_tick();
        dut.rst_n = 1;
    }

    void raw_tick() {
        dut.clk = 0;
        dut.eval();
        dut.clk = 1;
        dut.eval();
    }

    void drive(const In& in) {
        dut.acc_valid_q = in.acc_valid ? 1 : 0;
        dut.acc_row_q = static_cast<uint16_t>(in.acc_row & 0xFFFu);
        dut.acc_half_q = in.acc_half ? 1 : 0;
        dut.acc_last_q = in.acc_last ? 1 : 0;
        for (int j = 0; j < kHalf; j++) {
            dut.acc_data_q[j] = static_cast<uint32_t>(in.acc_data[j]);
        }
        dut.ovw_valid_q = in.ovw_valid ? 1 : 0;
        dut.ovw_row_q = static_cast<uint16_t>(in.ovw_row & 0xFFFu);
        for (int c = 0; c < kCols; c++) {
            dut.ovw_data_q[c] = in.ovw_data[c];
        }
        dut.rd_valid_q = in.rd_valid ? 1 : 0;
        dut.rd_row_q = static_cast<uint16_t>(in.rd_row & 0xFFFu);
        dut.zero_start = in.zero_start ? 1 : 0;
    }

    Out sample_registered() const {
        Out o;
        o.rd_data_valid = dut.rd_data_valid_q != 0;
        for (int c = 0; c < kCols; c++) {
            o.rd_data[c] = dut.rd_data_q[c];
        }
        o.acc_commit_valid = dut.acc_commit_valid_q != 0;
        o.acc_commit_last = dut.acc_commit_last_q != 0;
        o.ovw_commit_valid = dut.ovw_commit_valid_q != 0;
        o.zero_busy = dut.zero_busy_q != 0;
        return o;
    }

    // One clock, with the given freeze state. Returns the combinational
    // rd_stall of the cycle plus the registered outputs after the edge.
    Out raw_step(const In& in, bool stall) {
        drive(in);
        rtl_replay::drive_stall(dut, stall);
        dut.clk = 0;
        dut.eval();
        Out o;
        o.rd_stall = dut.rd_stall != 0;
        dut.clk = 1;
        dut.eval();
        const Out post = sample_registered();
        o.rd_data_valid = post.rd_data_valid;
        o.rd_data = post.rd_data;
        o.acc_commit_valid = post.acc_commit_valid;
        o.acc_commit_last = post.acc_commit_last;
        o.ovw_commit_valid = post.ovw_commit_valid;
        o.zero_busy = post.zero_busy;
        return o;
    }

    bool row_busy(uint32_t row) const { return busy_rows.count(row) != 0; }

    // Drive one LOGICAL cycle: re-present `in` until a non-stalled cycle
    // accepts it, then run the reference model forward and check the outputs.
    Out cycle(const In& in) {
        // Rows whose write has landed become readable again.
        for (auto it = free_at.find(lc); it != free_at.end() && it->first == lc;) {
            busy_rows.erase(busy_rows.find(it->second));
            it = free_at.erase(it);
        }
        std::uniform_real_distribution<double> unif(0.0, 1.0);
        Out o;
        for (;;) {
            const bool stalled = stall_prob > 0.0 && unif(stall_rng) < stall_prob;
            o = raw_step(in, stalled);
            if (!stalled) {
                break;
            }
        }

        const uint64_t accepted = lc;
        if (in.acc_valid) {
            ref.accumulate_half(in.acc_row, in.acc_half, in.acc_data.data());
            exp_acc_commit[accepted + kRmwPipe] = in.acc_last;
            busy_rows.insert(in.acc_row);
            free_at.insert({accepted + kRmwPipe + 1, in.acc_row});
        }
        if (in.ovw_valid) {
            ref.load_row(in.ovw_row, in.ovw_data);
            exp_ovw_commit.insert(accepted + 1);
            busy_rows.insert(in.ovw_row);
            free_at.insert({accepted + 2, in.ovw_row});
        }
        if (in.rd_valid && !o.rd_stall) {
            exp_rd[accepted + kRdLatency] = ref.read_row(in.rd_row);
        }
        lc = accepted + 1;

        // The registered outputs just sampled are the ones visible during
        // logical cycle `lc`.
        const auto ac = exp_acc_commit.find(lc);
        INFO("logical cycle " << lc);
        REQUIRE(o.acc_commit_valid == (ac != exp_acc_commit.end()));
        if (ac != exp_acc_commit.end()) {
            REQUIRE(o.acc_commit_last == ac->second);
        }
        REQUIRE(o.ovw_commit_valid == (exp_ovw_commit.count(lc) != 0));
        const auto rd = exp_rd.find(lc);
        REQUIRE(o.rd_data_valid == (rd != exp_rd.end()));
        if (rd != exp_rd.end()) {
            for (int c = 0; c < kCols; c++) {
                INFO("column " << c);
                REQUIRE(o.rd_data[c] == rd->second[c]);
            }
        }
        return o;
    }

    void idle(int n = 1) {
        for (int i = 0; i < n; i++) {
            cycle(In{});
        }
    }

    // Drain the RMW/read pipes so the caller can start from a quiet unit.
    void quiesce() { idle(kRmwPipe + kRdLatency + 2); }

    // One TMEMRD, retried while denied. Returns the data the DUT presented;
    // cycle() has already compared it against the reference.
    Row32 read_row(uint32_t row) {
        In in;
        in.rd_valid = true;
        in.rd_row = row;
        for (;;) {
            const Out o = cycle(in);
            if (!o.rd_stall) {
                break;
            }
        }
        const Out o = cycle(In{});
        REQUIRE(o.rd_data_valid);
        return o.rd_data;
    }

    // Read back every architectural row and compare against the reference.
    void check_all_rows() {
        for (uint32_t r = 0; r < kRows; r++) {
            INFO("row " << r);
            const Row32 got = read_row(r);
            const Row32 want = ref.read_row(r);
            for (int c = 0; c < kCols; c++) {
                INFO("column " << c);
                REQUIRE(got[c] == want[c]);
            }
        }
    }
};

Half16 random_half(std::mt19937& rng) {
    Half16 v{};
    for (auto& x : v) {
        x = static_cast<int32_t>(rng());
    }
    return v;
}

Row32 random_full(std::mt19937& rng) {
    Row32 v{};
    for (auto& x : v) {
        x = rng();
    }
    return v;
}

// One tile drain: 16 consecutive beats at consecutive rows, one column half.
void drive_tile(TmemTb& tb, uint32_t base, bool half, std::mt19937& rng) {
    for (int i = 0; i < kHalf; i++) {
        In in;
        in.acc_valid = true;
        in.acc_row = base + static_cast<uint32_t>(i);
        in.acc_half = half;
        in.acc_last = (i == kHalf - 1);
        in.acc_data = random_half(rng);
        tb.cycle(in);
    }
}

} // namespace

TEST_CASE("TensorMem: powers up all-zero", "[rtl][tensor]") {
    TmemTb tb;
    for (uint32_t r : {0u, 1u, 2u, 3u, 255u, 256u, 510u, 511u}) {
        const Row32 got = tb.read_row(r);
        for (int c = 0; c < kCols; c++) {
            REQUIRE(got[c] == 0u);
        }
    }
}

TEST_CASE("TensorMem: a tile's accumulate beats commit at exactly +3 cycles",
          "[rtl][tensor]") {
    std::mt19937 rng(11);
    TmemTb tb;
    // Both halves of one 16-row tile: the beat driven at logical cycle L must
    // present its write (and fire its completion) at L+3, with acc_commit_last
    // on the 16th beat only. cycle() enforces both.
    drive_tile(tb, 64, false, rng);
    tb.quiesce();
    drive_tile(tb, 64, true, rng);
    tb.quiesce();
    tb.check_all_rows();
}

TEST_CASE("TensorMem: chained same-row tiles accumulate", "[rtl][tensor]") {
    std::mt19937 rng(12);
    TmemTb tb;
    // Back-to-back tiles over the SAME rows, the array's 16-cycle cadence
    // apart: each row's second RMW must read the value the first one wrote.
    // The rows recur 16 cycles apart, far beyond the depth-3 pipe, so no
    // interlock is needed — this is the test that would catch one being needed.
    for (int t = 0; t < 4; t++) {
        drive_tile(tb, 128, false, rng);
    }
    tb.quiesce();
    tb.check_all_rows();
}

TEST_CASE("TensorMem: overwrite port replaces a full row", "[rtl][tensor]") {
    std::mt19937 rng(13);
    TmemTb tb;
    drive_tile(tb, 32, false, rng);
    tb.quiesce();
    // TMEMLD-style full-row overwrite, then TMEMZ-style zeros. The driver
    // contract (no overwrite while an RMW is in flight) is why quiesce() is
    // here rather than an interlock in the unit.
    In ld;
    ld.ovw_valid = true;
    ld.ovw_row = 33;
    ld.ovw_data = random_full(rng);
    tb.cycle(ld);
    In zr;
    zr.ovw_valid = true;
    zr.ovw_row = 34;
    tb.cycle(zr);
    tb.quiesce();
    tb.check_all_rows();
}

TEST_CASE("TensorMem: out-of-range rows are clamped", "[rtl][tensor]") {
    std::mt19937 rng(14);
    TmemTb tb;
    // Seed a known value in row 88, then aim traffic at row 600, whose
    // in-range bits (parity 0, slice address 44) alias exactly row 88: a
    // dropped write is only provable against an aliasing row.
    In seed;
    seed.ovw_valid = true;
    seed.ovw_row = 88;
    seed.ovw_data = random_full(rng);
    tb.cycle(seed);
    tb.quiesce();
    const Row32 before = tb.read_row(88);

    for (int i = 0; i < 4; i++) {
        In in;
        in.acc_valid = true;
        in.acc_row = 600;
        in.acc_half = (i % 2) != 0;
        in.acc_last = (i == 3);
        in.acc_data = random_half(rng);
        tb.cycle(in); // completion still fires; the write is dropped
    }
    tb.quiesce();
    In ovw;
    ovw.ovw_valid = true;
    ovw.ovw_row = 4095;
    ovw.ovw_data = random_full(rng);
    tb.cycle(ovw);
    tb.quiesce();

    REQUIRE(tb.read_row(88) == before);
    const Row32 clamped = tb.read_row(600); // reads zero, normal timing
    for (int c = 0; c < kCols; c++) {
        REQUIRE(clamped[c] == 0u);
    }
    tb.check_all_rows();
}

TEST_CASE("TensorMem: the zero sweep clears every row in 256 cycles",
          "[rtl][tensor]") {
    std::mt19937 rng(15);
    TmemTb tb;
    drive_tile(tb, 0, false, rng);
    drive_tile(tb, 200, true, rng);
    tb.quiesce();

    In start;
    start.zero_start = true;
    Out o = tb.cycle(start);
    REQUIRE(o.zero_busy);
    tb.ref.reset();
    int busy_cycles = 1; // the cycle just observed
    while (true) {
        o = tb.cycle(In{});
        if (!o.zero_busy) {
            break;
        }
        busy_cycles++;
        REQUIRE(busy_cycles <= kSweepCycles);
    }
    REQUIRE(busy_cycles == kSweepCycles);
    tb.check_all_rows();
}

TEST_CASE("TensorMem: TMEMRD is granted on both parities under a drain",
          "[rtl][tensor]") {
    std::mt19937 rng(16);
    TmemTb tb;
    // Populate a block of rows, then read them back WHILE a drain into an
    // unrelated row range is running, alternating the read parity so both
    // slices are exercised against the accumulate stream.
    drive_tile(tb, 300, false, rng);
    drive_tile(tb, 300, true, rng);
    tb.quiesce();

    uint32_t base = 100;
    uint32_t read_row = 300;
    for (int i = 0; i < kHalf; i++) {
        In in;
        in.acc_valid = true;
        in.acc_row = base + static_cast<uint32_t>(i);
        in.acc_half = false;
        in.acc_last = (i == kHalf - 1);
        in.acc_data = random_half(rng);
        // Read the opposite parity from the accumulate row: never denied.
        in.rd_valid = true;
        in.rd_row = (read_row & ~1u) | (((base + static_cast<uint32_t>(i)) & 1u) ^ 1u);
        const Out o = tb.cycle(in);
        REQUIRE(!o.rd_stall);
    }
    tb.quiesce();
    tb.check_all_rows();
}

TEST_CASE("TensorMem: a same-parity TMEMRD is denied and succeeds on retry",
          "[rtl][tensor]") {
    std::mt19937 rng(17);
    TmemTb tb;
    drive_tile(tb, 400, false, rng);
    tb.quiesce();

    In in;
    in.acc_valid = true;
    in.acc_row = 40; // even
    in.acc_half = false;
    in.acc_data = random_half(rng);
    in.rd_valid = true;
    in.rd_row = 400; // even -> same parity -> denied
    Out o = tb.cycle(in);
    REQUIRE(o.rd_stall);

    // Retry with the request held stable (driver contract) while the drain
    // advances to the opposite parity: the read is granted.
    in.acc_row = 41; // odd
    o = tb.cycle(in);
    REQUIRE(!o.rd_stall);
    tb.quiesce();
    tb.check_all_rows();
}

TEST_CASE("TensorMem: a window seam denies a TMEMRD for two cycles",
          "[rtl][tensor]") {
    std::mt19937 rng(18);
    TmemTb tb;
    drive_tile(tb, 500, false, rng);
    tb.quiesce();

    // Two abutting tile drains engineered so the seam repeats a parity: one
    // drain's LAST row and the next drain's FIRST row are both odd — spec
    // §7.1's exactly-two-consecutive-cycles worst case for the blocked parity.
    In seam;
    seam.rd_valid = true;
    seam.rd_row = 503; // odd
    seam.acc_valid = true;
    seam.acc_half = false;
    seam.acc_row = 15; // odd -- last row of a drain
    seam.acc_data = random_half(rng);
    seam.acc_last = true;
    Out o = tb.cycle(seam);
    REQUIRE(o.rd_stall);
    seam.acc_row = 9; // odd -- first row of the next drain
    seam.acc_last = false;
    o = tb.cycle(seam);
    REQUIRE(o.rd_stall);
    seam.acc_row = 10; // even
    o = tb.cycle(seam);
    REQUIRE(!o.rd_stall);
    seam.rd_valid = false;
    seam.acc_valid = false;
    tb.quiesce();
    tb.check_all_rows();
}

TEST_CASE("TensorMem: randomized mixed traffic under stall storms",
          "[rtl][tensor]") {
    const uint32_t seed = seed_from_env();
    std::mt19937 rng(seed);
    TmemTb tb;
    tb.stall_prob = 0.3;
    tb.stall_rng.seed(seed ^ 0x5A5Au);

    // A stream of tile drains at random bases and halves, interleaved with
    // overwrites (only when the RMW pipe is empty) and TMEMRD requests — the
    // driver contract, enforced by the generator rather than by the unit. A
    // read candidate must be safe for the WHOLE time the request may be held:
    // a denied request is re-presented next cycle, so a row the running drain
    // is about to write is excluded, not just a row already in flight. Rows
    // beyond TMEM are always safe — the unit reads them as zero and drops
    // their writes, exactly like the reference.
    In pending_rd;
    bool rd_held = false;
    for (int tile = 0; tile < 24; tile++) {
        // 16-aligned so consecutive tiles' row ranges are identical or
        // disjoint: a partially overlapping draw could revisit a row fewer
        // than rmw_pipeline_depth cycles after its previous beat, which is
        // illegal stimulus (the accumulate pipe is interlock-free because a
        // row recurs no sooner than the 16-cycle tile cadence) and would
        // silently lose an accumulate. Range overshoots kRows so clamped
        // rows stay covered.
        const uint32_t base = (rng() % (kRows + 64)) & ~15u;
        const bool half = (rng() % 2) != 0;
        auto rd_safe = [&](uint32_t row) {
            if (row >= kRows) {
                return true;
            }
            return !tb.row_busy(row) && (row < base || row > base + kHalf - 1);
        };
        for (int i = 0; i < kHalf; i++) {
            In in;
            in.acc_valid = true;
            in.acc_row = base + static_cast<uint32_t>(i);
            in.acc_half = half;
            in.acc_last = (i == kHalf - 1);
            in.acc_data = random_half(rng);
            if (rd_held) {
                in.rd_valid = true;
                in.rd_row = pending_rd.rd_row;
            } else if (rng() % 3 == 0) {
                const uint32_t row = rng() % (kRows + 32); // sometimes clamps
                if (rd_safe(row)) {
                    in.rd_valid = true;
                    in.rd_row = row;
                }
            }
            const Out o = tb.cycle(in);
            rd_held = in.rd_valid && o.rd_stall;
            pending_rd.rd_row = in.rd_row;
        }
        while (rd_held) {
            In in;
            in.rd_valid = true;
            in.rd_row = pending_rd.rd_row;
            const Out o = tb.cycle(in);
            rd_held = o.rd_stall;
        }
        if (rng() % 2 == 0) {
            tb.quiesce(); // the overwrite contract needs an empty RMW pipe
            In ovw;
            ovw.ovw_valid = true;
            ovw.ovw_row = rng() % (kRows + 16);
            ovw.ovw_data = random_full(rng);
            tb.cycle(ovw);
        }
        tb.idle(rng() % 4);
    }
    tb.quiesce();
    tb.check_all_rows();
}
