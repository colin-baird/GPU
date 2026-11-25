// tb_tensor_array — L1 verification of the dot-product-unit array datapath.
//
// Oracle: the sim functional model's execute_tmma_tile() (the golden tile math). Timing
// reference: the RTL-truth constants of the broadcast datapath — the input stage at the
// array's edge, the multipliers' three registers and the adder tree's two ranks — so an
// activation row presented at the PORT is on the output flops exactly 1 + 3 + 2 = 6 cycles
// later (spec §4.6.1).
//
// Method: every test builds a logical-cycle schedule (activation beats with their slot, and
// the weight plane on each run's commit cycle) plus the expected per-cycle output stream, then
// runs it through the DUT with optional stall injection. Stalled cycles freeze the schedule
// (the producer contract) and must hold all outputs. THE PLANE CONTRACT: both weight planes
// carry random garbage on every physical cycle except the unfrozen commit cycle of a run, and
// then only the run's own slot carries its tile, so any read of a plane outside the commit
// edge corrupts the oracle comparison. Activation data and slot are garbage between beats.
#include "catch.hpp"

#include "Vtensor_array.h"
#include "verilated.h"

#include "stall_pin.h"

#include "gpu_sim/functional/alu.h"
#include "gpu_sim/types.h"

#include <array>
#include <cstdint>
#include <cstdlib>
#include <map>
#include <random>
#include <set>
#include <vector>

// tensor_array takes the §4.7 freeze as one replica per dot-product unit, so every drive
// site below goes through drive_stall() rather than assigning the pin.
template <>
struct rtl_replay::StallReplicas<Vtensor_array> {
    static constexpr int kBits = rtl_replay::kTensorArrayStallReplicas;
};

namespace {

constexpr int kDim = static_cast<int>(gpu_sim::TENSOR_ARRAY_DIM); // 16
constexpr int kInStage = 1;  // the input stage at the array's edge
constexpr int kMacPipe = 3;  // prim_mult8_s_p3's operand, multiply and product registers
constexpr int kSumPipe = 2;  // the adder tree's ranks, output register included
constexpr int kLat = kInStage + kMacPipe + kSumPipe;   // port entry -> output flops
constexpr int kSlots = 2;    // tensor_array's default SLOTS
constexpr int kRowWords = 4; // 128-bit row
constexpr int kPlaneWords = kDim * kRowWords;

using Row8 = std::array<int8_t, gpu_sim::TENSOR_ARRAY_DIM>;
using Tile8 = std::array<Row8, gpu_sim::TENSOR_ARRAY_DIM>;

struct TileJob {
    uint64_t a_start = 0; // logical cycle of activation beat 0
    int slot = 0;
    Tile8 a{};
    Tile8 b{};
};

struct BeatIn {
    bool a_valid = false;
    int slot = 0;
    Row8 a_row{};
    bool commit = false; // this logical cycle is a run's weight-commit cycle
    int commit_slot = 0;
    const Tile8* weights = nullptr;
};

struct RowOut {
    int idx = 0;
    std::array<int32_t, gpu_sim::TENSOR_ARRAY_DIM> data{};
};

struct SampledOut {
    uint8_t valid = 0;
    uint8_t idx = 0;
    uint8_t last = 0;
    std::array<int32_t, gpu_sim::TENSOR_ARRAY_DIM> data{};
};

// The array's lanes are TENSOR_ARRAY_PSUM_W = 20 signed bits (tensor_pkg.sv);
// tensor_core_cluster.sv sign-extends each to INT32 at the array -> tensor_mem edge, so the
// TB reproduces that sign-extension to compare against the oracle's INT32 values.
constexpr int kPsumW = 20;

int32_t unpack_out_lane(const uint32_t* words, int lane) {
    const int lo = lane * kPsumW;
    const int word = lo / 32;
    const int offset = lo % 32;
    uint32_t raw = words[word] >> offset;
    if (offset + kPsumW > 32) {
        // The lane straddles a word boundary; offset > 0 there, so the complementary shift
        // is never a shift by the word width.
        raw |= words[word + 1] << (32 - offset);
    }
    raw &= (1u << kPsumW) - 1u;
    int32_t value = static_cast<int32_t>(raw);
    if ((raw & (1u << (kPsumW - 1))) != 0) {
        value -= 1 << kPsumW;
    }
    return value;
}

uint32_t pack_word(const Row8& row, int w) {
    uint32_t word = 0;
    for (int byte = 0; byte < 4; byte++) {
        word |= static_cast<uint32_t>(static_cast<uint8_t>(row[w * 4 + byte])) << (8 * byte);
    }
    return word;
}

Tile8 random_tile(std::mt19937& rng) {
    Tile8 t;
    for (auto& row : t) {
        for (auto& v : row) {
            v = static_cast<int8_t>(rng());
        }
    }
    return t;
}

Tile8 const_tile(int8_t v) {
    Tile8 t;
    for (auto& row : t) {
        row.fill(v);
    }
    return t;
}

Tile8 identity_tile() {
    Tile8 t = const_tile(0);
    for (int i = 0; i < kDim; i++) {
        t[i][i] = 1;
    }
    return t;
}

uint32_t env_seed(uint32_t fallback) {
    const char* env = std::getenv("RTL_TB_SEED");
    return env != nullptr ? static_cast<uint32_t>(std::atoi(env)) : fallback;
}

struct ArrayTb {
    Vtensor_array dut;
    uint64_t lc = 0; // logical (accepted) cycle count since reset release
    std::mt19937 junk{0x6A6B};

    ArrayTb() {
        dut.rst_n = 0;
        rtl_replay::drive_stall(dut, false);
        drive(BeatIn{}, false);
        tick();
        tick();
        dut.rst_n = 1;
    }

    void tick() {
        dut.clk = 0;
        dut.eval();
        dut.clk = 1;
        dut.eval();
    }

    // Drives one physical cycle. The selected plane carries its tile only when this is an
    // unfrozen commit cycle; every other plane word is garbage.
    void drive(const BeatIn& in, bool stalled) {
        dut.a_row_valid_q = in.a_valid ? 1 : 0;
        dut.a_row_slot_q = in.a_valid ? in.slot : (junk() & 1u);
        for (int w = 0; w < kRowWords; w++) {
            dut.a_row_data_q[w] = in.a_valid ? pack_word(in.a_row, w) : junk();
        }
        for (int s = 0; s < kSlots; s++) {
            const bool live = in.commit && !stalled && in.commit_slot == s;
            for (int k = 0; k < kDim; k++) {
                for (int w = 0; w < kRowWords; w++) {
                    dut.w_plane_q[s * kPlaneWords + k * kRowWords + w] =
                        live ? pack_word((*in.weights)[k], w) : junk();
                }
            }
        }
    }

    SampledOut sample() const {
        SampledOut s;
        s.valid = dut.out_row_valid_q;
        s.idx = dut.out_row_idx_q;
        s.last = dut.out_row_last_q;
        for (int j = 0; j < kDim; j++) {
            s.data[j] = unpack_out_lane(&dut.out_row_data_q[0], j);
        }
        return s;
    }

    // Builds the per-logical-cycle schedule and expected output stream for a set of tile
    // jobs, then runs them. A logical cycle in `forced_stalls` is frozen for `forced_len`
    // physical cycles before it is accepted; other cycles stall with `stall_prob`.
    void run(const std::vector<TileJob>& jobs, double stall_prob, uint32_t stall_seed,
             const std::set<uint64_t>& forced_stalls = {}, int forced_len = 2) {
        std::map<uint64_t, BeatIn> inputs;
        std::map<uint64_t, RowOut> expected;
        uint64_t last_cycle = kLat + 8;
        for (const TileJob& job : jobs) {
            const auto c = gpu_sim::execute_tmma_tile(job.a, job.b);
            for (int i = 0; i < kDim; i++) {
                const uint64_t t = job.a_start + i;
                inputs[t].a_valid = true;
                inputs[t].slot = job.slot;
                inputs[t].a_row = job.a[i];
                RowOut& out = expected[t + kLat];
                out.idx = i;
                out.data = c[i];
                last_cycle = std::max(last_cycle, t + kLat + 4);
            }
            // The commit cycle is the one after row 0's beat: the input stage holds row 0.
            BeatIn& commit = inputs[job.a_start + 1];
            commit.commit = true;
            commit.commit_slot = job.slot;
            commit.weights = &job.b;
        }

        std::mt19937 stall_rng(stall_seed);
        std::uniform_real_distribution<double> unif(0.0, 1.0);
        SampledOut prev = sample();
        int forced_left = -1;
        uint64_t forced_lc = ~uint64_t{0};
        while (lc < last_cycle) {
            bool stalled = unif(stall_rng) < stall_prob;
            if (forced_stalls.count(lc) != 0) {
                if (forced_lc != lc) {
                    forced_lc = lc;
                    forced_left = forced_len;
                }
                if (forced_left > 0) {
                    forced_left--;
                    stalled = true;
                }
            }
            const auto in_it = inputs.find(lc);
            drive(in_it != inputs.end() ? in_it->second : BeatIn{}, stalled);
            rtl_replay::drive_stall(dut, stalled);
            tick();
            const SampledOut now = sample();
            if (stalled) {
                // Freeze contract: every committed output holds.
                REQUIRE(now.valid == prev.valid);
                REQUIRE(now.idx == prev.idx);
                REQUIRE(now.last == prev.last);
                REQUIRE(now.data == prev.data);
            } else {
                lc++;
                const auto exp_it = expected.find(lc);
                if (exp_it == expected.end()) {
                    INFO("logical cycle " << lc);
                    REQUIRE(now.valid == 0);
                } else {
                    const RowOut& exp = exp_it->second;
                    INFO("logical cycle " << lc << " row " << exp.idx);
                    REQUIRE(now.valid == 1);
                    REQUIRE(static_cast<int>(now.idx) == exp.idx);
                    REQUIRE(static_cast<bool>(now.last) == (exp.idx == kDim - 1));
                    for (int j = 0; j < kDim; j++) {
                        INFO("column " << j);
                        REQUIRE(now.data[j] == exp.data[j]);
                    }
                }
            }
            prev = now;
        }
    }
};

// Every logical cycle within one of a run's commit cycle or its tile boundary (row 0's beat,
// the last row's beat and the cycles either side).
std::set<uint64_t> boundary_cycles(const std::vector<TileJob>& jobs) {
    std::set<uint64_t> out;
    for (const TileJob& job : jobs) {
        for (int d = -1; d <= 2; d++) {
            if (static_cast<int64_t>(job.a_start) + d >= 0) {
                out.insert(job.a_start + d);
            }
        }
        out.insert(job.a_start + kDim - 1);
        out.insert(job.a_start + kDim);
    }
    return out;
}

} // namespace

TEST_CASE("TensorArray: single tile from idle lands rows at exactly entry+6",
          "[rtl][tensor]") {
    std::mt19937 rng(1);
    ArrayTb tb;
    // Activation beats 0..15 -> rows valid exactly at logical cycles 6..21 (the run() model
    // enforces valid-low elsewhere).
    tb.run({{0, 0, random_tile(rng), random_tile(rng)}}, 0.0, 0);
}

TEST_CASE("TensorArray: back-to-back tiles alternating slots sustain the cadence",
          "[rtl][tensor]") {
    std::mt19937 rng(2);
    ArrayTb tb;
    std::vector<TileJob> jobs;
    for (int n = 0; n < 6; n++) {
        // Distinct tiles back-to-back: tile n's last row must multiply against tile n's
        // weights on the edge that commits tile n+1's, from the other slot.
        jobs.push_back({static_cast<uint64_t>(16 * n), n % 2, random_tile(rng),
                        random_tile(rng)});
    }
    tb.run(jobs, 0.0, 0);
}

TEST_CASE("TensorArray: back-to-back tiles from one slot", "[rtl][tensor]") {
    std::mt19937 rng(7);
    ArrayTb tb;
    std::vector<TileJob> jobs;
    for (int n = 0; n < 4; n++) {
        jobs.push_back({static_cast<uint64_t>(16 * n), 1, random_tile(rng), random_tile(rng)});
    }
    tb.run(jobs, 0.0, 0);
}

TEST_CASE("TensorArray: gapped runs re-anchor timing per tile", "[rtl][tensor]") {
    std::mt19937 rng(3);
    ArrayTb tb;
    tb.run({{0, 0, random_tile(rng), random_tile(rng)},
            {17, 1, random_tile(rng), random_tile(rng)},
            {41, 1, random_tile(rng), random_tile(rng)},
            {77, 0, random_tile(rng), random_tile(rng)}},
           0.0, 0);
}

TEST_CASE("TensorArray: signed extremes match the functional oracle", "[rtl][tensor]") {
    std::mt19937 rng(4);
    ArrayTb tb;
    Tile8 checker;
    for (int i = 0; i < kDim; i++) {
        for (int k = 0; k < kDim; k++) {
            checker[i][k] = ((i + k) % 2 == 0) ? int8_t{127} : int8_t{-128};
        }
    }
    tb.run({{0, 0, const_tile(-128), const_tile(-128)},   // max positive products
            {16, 1, const_tile(127), const_tile(127)},
            {32, 0, checker, checker},                    // mixed-sign
            {48, 1, random_tile(rng), identity_tile()},   // C = sext(A)
            {64, 0, const_tile(0), random_tile(rng)},
            {80, 1, const_tile(127), const_tile(-128)}},  // most negative sum
           0.0, 0);
}

TEST_CASE("TensorArray: randomized tiles, slots and schedules match the oracle",
          "[rtl][tensor]") {
    std::mt19937 rng(env_seed(0xF00D));
    ArrayTb tb;
    std::vector<TileJob> jobs;
    uint64_t start = 0;
    for (int n = 0; n < 200; n++) {
        jobs.push_back({start, static_cast<int>(rng() % kSlots), random_tile(rng),
                        random_tile(rng)});
        start += 16 + (rng() % 3 == 0 ? rng() % 9 : 0); // mostly back-to-back
    }
    tb.run(jobs, 0.0, 0);
}

TEST_CASE("TensorArray: stall storms freeze the unit in lockstep", "[rtl][tensor]") {
    std::mt19937 rng(6);
    ArrayTb tb;
    std::vector<TileJob> jobs;
    uint64_t start = 0;
    for (int n = 0; n < 12; n++) {
        jobs.push_back({start, n % 2, random_tile(rng), random_tile(rng)});
        start += 16 + (n % 4 == 3 ? 5 : 0);
    }
    tb.run(jobs, 0.3, 0xBEEF);
}

TEST_CASE("TensorArray: freezes on commit cycles and tile boundaries", "[rtl][tensor]") {
    std::mt19937 rng(8);
    std::vector<TileJob> jobs;
    uint64_t start = 0;
    for (int n = 0; n < 8; n++) {
        jobs.push_back({start, n % 2, random_tile(rng), random_tile(rng)});
        start += 16 + (n == 3 ? 3 : 0);
    }
    const std::set<uint64_t> forced = boundary_cycles(jobs);
    SECTION("one frozen cycle at each") {
        ArrayTb tb;
        tb.run(jobs, 0.0, 0, forced, 1);
    }
    SECTION("three frozen cycles at each") {
        ArrayTb tb;
        tb.run(jobs, 0.0, 0, forced, 3);
    }
    SECTION("forced freezes under a background storm") {
        ArrayTb tb;
        tb.run(jobs, 0.2, 0xC0FFEE, forced, 2);
    }
}
