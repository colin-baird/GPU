// tb_tensor_array — L1 verification of the systolic array datapath.
//
// Oracle: the sim functional model's execute_tmma_tile() (the golden tile
// math). Timing reference: the RTL-truth constants of the standard
// column-flow dataflow — the 2*DIM nearest-neighbor hops, the 3-stage MAC
// pipeline in every PE (tensor_pe.sv), and the beat-bus input register at the
// array's own edge (tensor_array.sv) — so activation-row entry at the PORT to
// output-row commit is exactly 2*DIM + 3 + 1 = 36 cycles, and a tile whose
// weight stream starts at S (activation row i presented at S+1+i) commits rows
// S+37..S+52 (spec §4.6.1).
//
// Method: every test builds a logical-cycle schedule (weight beats,
// activation beats) plus the expected per-cycle output stream, then runs it
// through the DUT with optional random stall injection. Stalled cycles
// freeze the schedule (the producer contract) and must hold all outputs.
#include "catch.hpp"

#include "Vtensor_array.h"
#include "verilated.h"

#include "stall_pin.h"

#include "gpu_sim/functional/alu.h"
#include "gpu_sim/types.h"

#include <array>
#include <cstdint>
#include <map>
#include <random>
#include <vector>

// tensor_array takes the §4.7 freeze as one replica per PE row, so every drive
// site below goes through drive_stall() rather than assigning the pin.
template <>
struct rtl_replay::StallReplicas<Vtensor_array> {
    static constexpr int kBits = rtl_replay::kTensorArrayStallReplicas;
};

namespace {

constexpr int kDim = static_cast<int>(gpu_sim::TENSOR_ARRAY_DIM); // 16
constexpr int kMacPipe = 3;             // tensor_pe.sv's 3-stage MAC pipeline
constexpr int kInStage = 1;             // the beat-bus input register at the edge
constexpr int kLat = 2 * kDim + kMacPipe + kInStage;   // port entry -> commit

using Tile8 = std::array<std::array<int8_t, gpu_sim::TENSOR_ARRAY_DIM>,
                         gpu_sim::TENSOR_ARRAY_DIM>;

struct TileJob {
    uint64_t w_start = 0; // logical cycle of weight beat 0
    Tile8 a{};
    Tile8 b{};
};

struct BeatIn {
    bool w_valid = false;
    std::array<int8_t, gpu_sim::TENSOR_ARRAY_DIM> w_row{};
    bool a_valid = false;
    std::array<int8_t, gpu_sim::TENSOR_ARRAY_DIM> a_row{};
};

struct RowOut {
    bool valid = false;
    int idx = 0;
    std::array<int32_t, gpu_sim::TENSOR_ARRAY_DIM> data{};
};

struct SampledOut {
    uint8_t valid = 0;
    uint8_t idx = 0;
    uint8_t last = 0;
    std::array<int32_t, gpu_sim::TENSOR_ARRAY_DIM> data{};
};

// The array's in-grid datapath is TENSOR_ARRAY_PSUM_W = 2*TENSOR_ACT_W +
// $clog2(TENSOR_ARRAY_DIM) = 20 signed bits (tensor_pkg.sv), so out_row_data_q
// packs kDim lanes of 20 bits rather than one INT32 word per lane;
// tensor_core_cluster.sv sign-extends each lane to INT32 as pure wiring at the
// array -> tensor_mem edge. This TB watches the array alone, so it reproduces
// that sign-extension to read the INT32 value the oracle computes. The
// narrowing is bit-exact: a raw tile dot product is bounded by kDim * 16384.
constexpr int kPsumW = 20;

int32_t unpack_out_lane(const uint32_t* words, int lane) {
    const int lo = lane * kPsumW;
    const int word = lo / 32;
    const int offset = lo % 32;
    uint32_t raw = words[word] >> offset;
    if (offset + kPsumW > 32) {
        // The lane straddles a word boundary; offset > 0 there, so the
        // complementary shift is never a shift by the word width.
        raw |= words[word + 1] << (32 - offset);
    }
    raw &= (1u << kPsumW) - 1u;
    int32_t value = static_cast<int32_t>(raw);
    if ((raw & (1u << (kPsumW - 1))) != 0) {
        value -= 1 << kPsumW;
    }
    return value;
}

void pack_row(const std::array<int8_t, gpu_sim::TENSOR_ARRAY_DIM>& row,
              VlWide<4>& port) {
    for (int w = 0; w < 4; w++) {
        uint32_t word = 0;
        for (int byte = 0; byte < 4; byte++) {
            word |= static_cast<uint32_t>(static_cast<uint8_t>(row[w * 4 + byte]))
                    << (8 * byte);
        }
        port[w] = word;
    }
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

struct ArrayTb {
    Vtensor_array dut;
    uint64_t lc = 0; // logical (accepted) cycle count since reset release

    ArrayTb() {
        dut.rst_n = 0;
        rtl_replay::drive_stall(dut, false);
        drive(BeatIn{});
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

    void drive(const BeatIn& in) {
        dut.w_row_valid_q = in.w_valid ? 1 : 0;
        dut.a_row_valid_q = in.a_valid ? 1 : 0;
        pack_row(in.w_row, dut.w_row_data_q);
        pack_row(in.a_row, dut.a_row_data_q);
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

    // Build the per-logical-cycle input schedule and expected output stream
    // for a set of tile jobs, then run them with optional stall injection.
    void run(const std::vector<TileJob>& jobs, double stall_prob,
             uint32_t stall_seed) {
        std::map<uint64_t, BeatIn> inputs;
        std::map<uint64_t, RowOut> expected;
        uint64_t last_cycle = kLat + 8;
        for (const TileJob& job : jobs) {
            const auto c = gpu_sim::execute_tmma_tile(job.a, job.b);
            for (int k = 0; k < kDim; k++) {
                inputs[job.w_start + k].w_valid = true;
                inputs[job.w_start + k].w_row = job.b[k];
            }
            for (int i = 0; i < kDim; i++) {
                const uint64_t t = job.w_start + 1 + i; // a_start = w_start + 1
                inputs[t].a_valid = true;
                inputs[t].a_row = job.a[i];
                RowOut& out = expected[t + kLat];
                out.valid = true;
                out.idx = i;
                out.data = c[i];
                last_cycle = std::max(last_cycle, t + kLat + 4);
            }
        }

        std::mt19937 stall_rng(stall_seed);
        std::uniform_real_distribution<double> unif(0.0, 1.0);
        SampledOut prev = sample();
        while (lc < last_cycle) {
            const auto in_it = inputs.find(lc);
            drive(in_it != inputs.end() ? in_it->second : BeatIn{});
            const bool stalled = unif(stall_rng) < stall_prob;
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

} // namespace

TEST_CASE("TensorArray: single tile from idle commits rows at exactly entry+36",
          "[rtl][tensor]") {
    std::mt19937 rng(1);
    ArrayTb tb;
    // Weight beats 0..15, activation beats 1..16 -> rows valid exactly at
    // logical cycles 37..52 (the run() model enforces valid-low elsewhere).
    tb.run({{0, random_tile(rng), random_tile(rng)}}, 0.0, 0);
}

TEST_CASE("TensorArray: back-to-back tiles sustain the 16-cycle cadence",
          "[rtl][tensor]") {
    std::mt19937 rng(2);
    ArrayTb tb;
    std::vector<TileJob> jobs;
    for (int n = 0; n < 4; n++) {
        // Distinct tiles back-to-back: catches double-buffer slot/flip bugs
        // that identical tiles would mask. Output rows must be contiguous
        // (valid every cycle, 37..100) — the expected map enforces both.
        jobs.push_back({static_cast<uint64_t>(16 * n), random_tile(rng),
                        random_tile(rng)});
    }
    tb.run(jobs, 0.0, 0);
}

TEST_CASE("TensorArray: gapped tiles re-anchor timing per tile",
          "[rtl][tensor]") {
    std::mt19937 rng(3);
    ArrayTb tb;
    tb.run({{0, random_tile(rng), random_tile(rng)},
            {41, random_tile(rng), random_tile(rng)},
            {77, random_tile(rng), random_tile(rng)}},
           0.0, 0);
}

TEST_CASE("TensorArray: signed extremes match the functional oracle",
          "[rtl][tensor]") {
    std::mt19937 rng(4);
    ArrayTb tb;
    Tile8 checker;
    for (int i = 0; i < kDim; i++) {
        for (int k = 0; k < kDim; k++) {
            checker[i][k] = ((i + k) % 2 == 0) ? int8_t{127} : int8_t{-128};
        }
    }
    tb.run({{0, const_tile(-128), const_tile(-128)},   // max positive products
            {16, const_tile(127), const_tile(127)},
            {32, checker, checker},                    // mixed-sign
            {48, random_tile(rng), identity_tile()},   // C = sext(A)
            {64, const_tile(0), random_tile(rng)}},
           0.0, 0);
}

TEST_CASE("TensorArray: randomized tiles and schedules match the oracle",
          "[rtl][tensor]") {
    const uint32_t seed = []() {
        const char* env = std::getenv("RTL_TB_SEED");
        return env != nullptr ? static_cast<uint32_t>(std::atoi(env))
                              : uint32_t{0xF00D};
    }();
    std::mt19937 rng(seed);
    ArrayTb tb;
    std::vector<TileJob> jobs;
    uint64_t start = 0;
    for (int n = 0; n < 200; n++) {
        jobs.push_back({start, random_tile(rng), random_tile(rng)});
        start += 16 + (rng() % 3 == 0 ? rng() % 9 : 0); // mostly back-to-back
    }
    tb.run(jobs, 0.0, 0);
}

TEST_CASE("TensorArray: stall storms freeze the unit in lockstep",
          "[rtl][tensor]") {
    std::mt19937 rng(6);
    ArrayTb tb;
    std::vector<TileJob> jobs;
    for (int n = 0; n < 8; n++) {
        jobs.push_back({static_cast<uint64_t>(16 * n), random_tile(rng),
                        random_tile(rng)});
    }
    tb.run(jobs, 0.3, 0xBEEF);
}
