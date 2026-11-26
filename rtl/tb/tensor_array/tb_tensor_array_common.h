// Shared L1 scenario suite for rtl/core/tensor_array.sv, templated on the Verilated model
// class and its SLOTS so one suite runs against every parameter shape and against the
// deliberately broken copies in tb/tensor_array/mutants/.
//
// References. Values: an independent triple-loop restatement of spec §4.6.1's port
// mapping (byte k of beat i = A[i][k], byte j of plane row k = B[k][j], lane j of output
// row i = sum over k of A[i][k]*B[k][j]), cross-checked against the functional oracle
// execute_tmma_tile() on every tile, so an orientation error the RTL and the simulator
// share still fails here. Timing: the pinned constants of §4.6.1, L = 1 + 3 + 2 = 6 from
// the port to the output flops, with the weight commit on the cycle after row 0's beat.
// Nothing here is read off the DUT or the timing model.
//
// The schedule is written in LOGICAL (unfrozen) cycles. Every unfrozen cycle compares the
// whole output face against the expected stream, so an early, late, extra or missing row
// fails as loudly as a wrong value; every frozen cycle requires every output to hold.
//
// Plane contract: every plane carries fresh random garbage on every physical cycle except
// a run's UNFROZEN commit cycle, and then only the run's own slot carries the tile. A
// plane read on any other cycle, or from any other slot, corrupts the comparison.
// Activation data and slot are garbage on every cycle without a beat.
#ifndef RTL_TB_TENSOR_ARRAY_TB_TENSOR_ARRAY_COMMON_H_
#define RTL_TB_TENSOR_ARRAY_TB_TENSOR_ARRAY_COMMON_H_

#include "catch.hpp"
#include "verilated.h"

#include "stall_pin.h"

#include "gpu_sim/functional/alu.h"
#include "gpu_sim/types.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <map>
#include <random>
#include <set>
#include <vector>

// tensor_array takes the §4.7 freeze as one replica per dot-product unit, so every drive
// site goes through drive_stall(); each Verilated class names its replica count here.
#define TENSOR_ARRAY_STALL_REPLICAS(MODEL)                              \
    template <>                                                         \
    struct rtl_replay::StallReplicas<MODEL> {                           \
        static constexpr int kBits = rtl_replay::kTensorArrayStallReplicas; \
    }

namespace tensor_array_tb {

constexpr int kDim = static_cast<int>(gpu_sim::TENSOR_ARRAY_DIM);  // 16
constexpr int kInStage = 1;  // the input stage at the array's edge
constexpr int kMacPipe = 3;  // prim_mult8_s_p3's operand, multiply and product registers
constexpr int kSumPipe = 2;  // the adder tree's ranks, output register included
constexpr int kLat = kInStage + kMacPipe + kSumPipe;  // port entry -> output flops
constexpr int kRowWords = 4;                         // 128-bit row
constexpr int kPlaneWords = kDim * kRowWords;
// The lanes are TENSOR_ARRAY_PSUM_W = 20 signed bits; tensor_core_cluster.sv sign-extends
// each to INT32, so the TB does the same before comparing.
constexpr int kPsumW = 20;

using Row8 = std::array<int8_t, gpu_sim::TENSOR_ARRAY_DIM>;
using Tile8 = std::array<Row8, gpu_sim::TENSOR_ARRAY_DIM>;
using Row32 = std::array<int32_t, gpu_sim::TENSOR_ARRAY_DIM>;
using Tile32 = std::array<Row32, gpu_sim::TENSOR_ARRAY_DIM>;

struct TileJob {
    uint64_t a_start = 0;  // logical cycle of activation beat 0
    int slot = 0;
    Tile8 a{};
    Tile8 b{};
};

struct BeatIn {
    bool a_valid = false;
    int slot = 0;
    Row8 a_row{};
    bool commit = false;  // this logical cycle is a run's weight-commit cycle
    int commit_slot = 0;
    const Tile8* weights = nullptr;
};

struct RowOut {
    int idx = 0;
    Row32 data{};
};

struct SampledOut {
    uint8_t valid = 0;
    uint8_t idx = 0;
    uint8_t last = 0;
    Row32 data{};
};

// What a run actually visited, so a scenario can require that its point was reached.
struct Coverage {
    uint64_t commits = 0;           // unfrozen commit cycles
    uint64_t frozen_commit = 0;     // frozen physical cycles presenting a commit cycle
    uint64_t frozen_row0 = 0;       // frozen physical cycles presenting a row-0 beat
    uint64_t frozen_out_valid = 0;  // frozen cycles holding a valid output row
    uint64_t frozen_mid_tree = 0;   // frozen cycles with no beat but rows in flight
    uint64_t abut_same_slot = 0;    // runs abutting a predecessor with the same slot
    uint64_t abut_new_slot = 0;     // runs abutting a predecessor with another slot

    void add(const Coverage& o) {
        commits += o.commits;
        frozen_commit += o.frozen_commit;
        frozen_row0 += o.frozen_row0;
        frozen_out_valid += o.frozen_out_valid;
        frozen_mid_tree += o.frozen_mid_tree;
        abut_same_slot += o.abut_same_slot;
        abut_new_slot += o.abut_new_slot;
    }
};

inline int32_t unpack_out_lane(const uint32_t* words, int lane) {
    const int lo = lane * kPsumW;
    const int word = lo / 32;
    const int offset = lo % 32;
    uint32_t raw = words[word] >> offset;
    if (offset + kPsumW > 32) {
        // offset > 0 here, so the complementary shift is never by the word width.
        raw |= words[word + 1] << (32 - offset);
    }
    raw &= (1u << kPsumW) - 1u;
    int32_t value = static_cast<int32_t>(raw);
    if ((raw & (1u << (kPsumW - 1))) != 0) {
        value -= 1 << kPsumW;
    }
    return value;
}

inline uint32_t pack_word(const Row8& row, int w) {
    uint32_t word = 0;
    for (int byte = 0; byte < 4; byte++) {
        word |= static_cast<uint32_t>(static_cast<uint8_t>(row[w * 4 + byte])) << (8 * byte);
    }
    return word;
}

inline Tile8 random_tile(std::mt19937& rng) {
    Tile8 t;
    for (auto& row : t) {
        for (auto& v : row) {
            v = static_cast<int8_t>(rng());
        }
    }
    return t;
}

inline Tile8 const_tile(int8_t v) {
    Tile8 t;
    for (auto& row : t) {
        row.fill(v);
    }
    return t;
}

inline Tile8 scaled_identity(int8_t v) {
    Tile8 t = const_tile(0);
    for (int i = 0; i < kDim; i++) {
        t[i][i] = v;
    }
    return t;
}

// Spec §4.6.1's mapping restated without the oracle.
inline Tile32 reference_tile(const Tile8& a, const Tile8& b) {
    Tile32 c{};
    for (int i = 0; i < kDim; i++) {
        for (int j = 0; j < kDim; j++) {
            int32_t sum = 0;
            for (int k = 0; k < kDim; k++) {
                sum += static_cast<int32_t>(a[i][k]) * static_cast<int32_t>(b[k][j]);
            }
            c[i][j] = sum;
        }
    }
    return c;
}

inline uint32_t env_seed(uint32_t fallback) {
    const char* env = std::getenv("RTL_TB_SEED");
    return env != nullptr ? static_cast<uint32_t>(std::atoi(env)) : fallback;
}

// Every logical cycle within one of a run's commit cycle or its tile boundary.
inline std::set<uint64_t> boundary_cycles(const std::vector<TileJob>& jobs) {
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

template <class Model, int kSlots>
struct ArrayTb {
    static_assert(kSlots >= 2 && (kSlots & (kSlots - 1)) == 0, "SLOTS is a power of two");

    Model dut;
    uint64_t lc = 0;  // logical (accepted) cycle count since reset release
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

    // One physical cycle's inputs. The committed slot carries its tile only on an unfrozen
    // commit cycle; every other plane word is garbage.
    void drive(const BeatIn& in, bool stalled) {
        dut.a_row_valid_q = in.a_valid ? 1 : 0;
        dut.a_row_slot_q = in.a_valid ? in.slot : static_cast<int>(junk() % kSlots);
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

    // `cycles` reset edges with garbage on every input (beats included when
    // `garbage_beats`); no output may be valid after any of them. Logical time restarts.
    void reset_with(int cycles, bool garbage_beats) {
        dut.rst_n = 0;
        rtl_replay::drive_stall(dut, false);
        for (int c = 0; c < cycles; c++) {
            BeatIn in;
            if (garbage_beats) {
                in.a_valid = true;
                in.slot = static_cast<int>(junk() % kSlots);
                for (auto& v : in.a_row) {
                    v = static_cast<int8_t>(junk());
                }
            }
            drive(in, false);
            tick();
            INFO("reset edge " << c);
            REQUIRE(dut.out_row_valid_q == 0);
        }
        dut.rst_n = 1;
        lc = 0;
    }

    // `n` unchecked unfrozen beats of a run that never completes (a reset follows).
    void partial_run(int n, int slot) {
        for (int i = 0; i < n; i++) {
            BeatIn in;
            in.a_valid = true;
            in.slot = slot;
            for (auto& v : in.a_row) {
                v = static_cast<int8_t>(junk());
            }
            drive(in, false);
            rtl_replay::drive_stall(dut, false);
            tick();
        }
    }

    // Builds the per-logical-cycle schedule and expected output stream for `jobs` (in
    // logical cycles counted from the last reset release) and runs it. A logical cycle in
    // `forced_stalls` is frozen for `forced_len` physical cycles before it is accepted;
    // every other physical cycle is frozen with probability `stall_prob`.
    Coverage run(const std::vector<TileJob>& jobs, double stall_prob, uint32_t stall_seed,
                 const std::set<uint64_t>& forced_stalls = {}, int forced_len = 2) {
        std::map<uint64_t, BeatIn> inputs;
        std::map<uint64_t, RowOut> expected;
        std::set<uint64_t> row0_beats;
        Coverage cov;
        uint64_t last_cycle = lc + kLat + 8;
        const TileJob* prev = nullptr;
        for (const TileJob& job : jobs) {
            REQUIRE(job.slot >= 0);
            REQUIRE(job.slot < kSlots);
            REQUIRE(job.a_start >= lc);
            if (prev != nullptr) {
                // The port contract: runs may abut, never overlap.
                REQUIRE(job.a_start >= prev->a_start + kDim);
                if (job.a_start == prev->a_start + kDim) {
                    (job.slot == prev->slot ? cov.abut_same_slot : cov.abut_new_slot)++;
                }
            }
            prev = &job;
            const Tile32 c = reference_tile(job.a, job.b);
            REQUIRE(c == gpu_sim::execute_tmma_tile(job.a, job.b));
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
            row0_beats.insert(job.a_start);
            // The commit cycle is the one after row 0's beat: the input stage holds row 0.
            BeatIn& commit = inputs[job.a_start + kInStage];
            commit.commit = true;
            commit.commit_slot = job.slot;
            commit.weights = &job.b;
        }

        std::mt19937 stall_rng(stall_seed);
        std::uniform_real_distribution<double> unif(0.0, 1.0);
        SampledOut prev_out = sample();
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
            const BeatIn in = in_it != inputs.end() ? in_it->second : BeatIn{};
            drive(in, stalled);
            rtl_replay::drive_stall(dut, stalled);
            tick();
            const SampledOut now = sample();
            if (stalled) {
                cov.frozen_commit += in.commit ? 1 : 0;
                cov.frozen_row0 += row0_beats.count(lc) != 0 ? 1 : 0;
                cov.frozen_out_valid += prev_out.valid != 0 ? 1 : 0;
                const auto pending = expected.upper_bound(lc);
                if (!in.a_valid && pending != expected.end() && pending->first <= lc + kLat) {
                    cov.frozen_mid_tree++;
                }
                // Freeze contract (§4.7): every committed output holds.
                INFO("frozen physical cycle presenting logical cycle " << lc);
                REQUIRE(now.valid == prev_out.valid);
                REQUIRE(now.idx == prev_out.idx);
                REQUIRE(now.last == prev_out.last);
                REQUIRE(now.data == prev_out.data);
            } else {
                cov.commits += in.commit ? 1 : 0;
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
            prev_out = now;
        }
        return cov;
    }
};

// ---------------------------------------------------------------------------
// Scenarios. Each names the claim it binds.

// A reset in the middle of a run, with beats driven through the reset edges, leaves
// no row in flight, and the first beat after release is counted as row 0. A beat counter
// or valid pipe that survived the reset would mis-place the commit or emit a stale row.
template <class Model, int kSlots>
void scenario_reset_mid_run(uint32_t seed) {
    std::mt19937 rng(seed);
    for (int partial : {1, 7, kDim - 1}) {
        INFO("beats before reset " << partial);
        {
            ArrayTb<Model, kSlots> tb;
            tb.partial_run(partial, kSlots - 1);
            tb.reset_with(3, true);
            // Beat 0 on the very first cycle after release.
            tb.run({{0, 0, random_tile(rng), random_tile(rng)}}, 0.0, 0);
        }
        {
            ArrayTb<Model, kSlots> tb;
            tb.partial_run(partial, 0);
            tb.reset_with(1, true);
            // Idle long enough for any surviving row to surface, then a tile.
            tb.run({{2 * kLat, kSlots - 1, random_tile(rng), random_tile(rng)}}, 0.0, 0);
        }
    }
}

// From idle, rows are valid at exactly beat + L and on no earlier cycle, each
// carrying its index and the last flag on index DIM-1.
template <class Model, int kSlots>
void scenario_latency_from_idle(uint32_t seed) {
    std::mt19937 rng(seed);
    for (uint64_t start : {uint64_t{0}, uint64_t{1}, uint64_t{5}}) {
        ArrayTb<Model, kSlots> tb;
        tb.run({{start, static_cast<int>(start % kSlots), random_tile(rng), random_tile(rng)}},
               0.0, 0);
    }
}

// Back-to-back runs on rotating slots at the full cadence.
template <class Model, int kSlots>
void scenario_back_to_back_rotating(uint32_t seed) {
    std::mt19937 rng(seed);
    ArrayTb<Model, kSlots> tb;
    std::vector<TileJob> jobs;
    for (int n = 0; n < 2 * kSlots + 2; n++) {
        jobs.push_back({static_cast<uint64_t>(kDim * n), n % kSlots, random_tile(rng),
                        random_tile(rng)});
    }
    const Coverage cov = tb.run(jobs, 0.0, 0);
    REQUIRE(cov.abut_new_slot > 0);
    REQUIRE(cov.commits == jobs.size());
}

// Every tile from the top slot; the other planes carry garbage on every cycle.
template <class Model, int kSlots>
void scenario_one_slot(uint32_t seed) {
    std::mt19937 rng(seed);
    ArrayTb<Model, kSlots> tb;
    std::vector<TileJob> jobs;
    for (int n = 0; n < 4; n++) {
        jobs.push_back({static_cast<uint64_t>(kDim * n), kSlots - 1, random_tile(rng),
                        random_tile(rng)});
    }
    const Coverage cov = tb.run(jobs, 0.0, 0);
    REQUIRE(cov.abut_same_slot == 3);
}

// Abutting runs that repeat, alternate and skip slots. A slot taken from anything but
// the run's own beats reads the previous run's slot at a change and passes at a repeat.
template <class Model, int kSlots>
void scenario_slot_patterns(uint32_t seed) {
    std::mt19937 rng(seed);
    const std::vector<int> pattern2 = {0, 1, 1, 0, 0, 0, 1, 0, 1, 1};
    const std::vector<int> pattern4 = {0, 3, 3, 1, 2, 2, 0, 3, 1, 1, 0, 2};
    const std::vector<int>& pattern = kSlots == 2 ? pattern2 : pattern4;
    ArrayTb<Model, kSlots> tb;
    std::vector<TileJob> jobs;
    uint64_t start = 0;
    for (size_t n = 0; n < pattern.size(); n++) {
        jobs.push_back({start, pattern[n] % kSlots, random_tile(rng), random_tile(rng)});
        start += kDim + (n == 5 ? 3 : 0);  // one gapped seam among the abutting ones
    }
    const Coverage cov = tb.run(jobs, 0.0, 0);
    REQUIRE(cov.abut_same_slot > 0);
    REQUIRE(cov.abut_new_slot > 0);
}

// Gapped runs re-anchor the commit per tile; the stationary weights survive idle.
template <class Model, int kSlots>
void scenario_gapped(uint32_t seed) {
    std::mt19937 rng(seed);
    ArrayTb<Model, kSlots> tb;
    tb.run({{0, 0, random_tile(rng), random_tile(rng)},
            {17, 1 % kSlots, random_tile(rng), random_tile(rng)},
            {41, 1 % kSlots, random_tile(rng), random_tile(rng)},
            {77, 0, random_tile(rng), random_tile(rng)}},
           0.0, 0);
}

// Signed extremes; a missing sign extension at any adder level shows here.
template <class Model, int kSlots>
void scenario_signed_extremes(uint32_t seed) {
    std::mt19937 rng(seed);
    ArrayTb<Model, kSlots> tb;
    Tile8 checker;
    for (int i = 0; i < kDim; i++) {
        for (int k = 0; k < kDim; k++) {
            checker[i][k] = ((i + k) % 2 == 0) ? int8_t{127} : int8_t{-128};
        }
    }
    Tile8 one_negative = const_tile(0);  // a single negative product per lane
    for (int i = 0; i < kDim; i++) {
        one_negative[i][(i * 5) % kDim] = -128;
    }
    tb.run({{0, 0, const_tile(-128), const_tile(-128)},  // largest positive sum
            {16, 1 % kSlots, const_tile(127), const_tile(127)},
            {32, 0, checker, checker},                    // mixed-sign
            {48, 1 % kSlots, random_tile(rng), scaled_identity(1)},  // C = sext(A)
            {64, 0, const_tile(0), random_tile(rng)},
            {80, 1 % kSlots, const_tile(127), const_tile(-128)},  // most negative sum
            {96, 0, one_negative, const_tile(127)},
            {112, 1 % kSlots, random_tile(rng), scaled_identity(-1)}},
           0.0, 0);
}

// The orientation of all three mappings. A one-hot A row i selects plane row i, so
// output row i must equal B row i lane for lane; a distinct-valued B makes a transposed
// plane, a reversed tap order or a swapped lane order visible.
template <class Model, int kSlots>
void scenario_orientation(uint32_t seed) {
    std::mt19937 rng(seed);
    Tile8 b;
    for (int k = 0; k < kDim; k++) {
        for (int j = 0; j < kDim; j++) {
            b[k][j] = static_cast<int8_t>(k * 7 - j * 3 + (k == j ? 40 : 0));
        }
    }
    const Tile8 one_hot = scaled_identity(1);
    const Tile32 c = reference_tile(one_hot, b);
    for (int i = 0; i < kDim; i++) {
        for (int j = 0; j < kDim; j++) {
            REQUIRE(c[i][j] == b[i][j]);
        }
    }
    Tile8 weights_of_k = const_tile(0);  // A[i][k] = k + 1 on row i's diagonal band
    for (int i = 0; i < kDim; i++) {
        for (int k = 0; k < kDim; k++) {
            weights_of_k[i][k] = static_cast<int8_t>(((i + k) % kDim == 0) ? k + 1 : 0);
        }
    }
    ArrayTb<Model, kSlots> tb;
    tb.run({{0, 0, one_hot, b},
            {16, 1 % kSlots, weights_of_k, b},
            {32, 0, random_tile(rng), b}},
           0.0, 0);
}

// No cross-tile contamination at an abutting seam. Tile n's weights are +I and tile
// n+1's are -I (or zero), so a row-15 product taken against tile n+1's weights, or a
// row-0 product against tile n's, flips a whole row's sign.
template <class Model, int kSlots>
void scenario_seam_isolation(uint32_t seed) {
    std::mt19937 rng(seed);
    const Tile8 plus = scaled_identity(1);
    const Tile8 minus = scaled_identity(-1);
    const Tile8 zero = const_tile(0);
    std::vector<TileJob> jobs;
    const Tile8* bs[] = {&plus, &minus, &plus, &zero, &plus, &minus};
    const int slots[] = {0, 1, 1, 0, 0, 1};
    for (int n = 0; n < 6; n++) {
        jobs.push_back({static_cast<uint64_t>(kDim * n), slots[n] % kSlots,
                        random_tile(rng), *bs[n]});
    }
    {
        ArrayTb<Model, kSlots> tb;
        tb.run(jobs, 0.0, 0);
    }
    for (int len : {1, 3}) {
        ArrayTb<Model, kSlots> tb;
        tb.run(jobs, 0.0, 0, boundary_cycles(jobs), len);
    }
}

// Randomized tiles, slots and spacings, no freezes.
template <class Model, int kSlots>
void scenario_random(uint32_t seed, int tiles) {
    std::mt19937 rng(seed);
    ArrayTb<Model, kSlots> tb;
    std::vector<TileJob> jobs;
    uint64_t start = 0;
    for (int n = 0; n < tiles; n++) {
        jobs.push_back({start, static_cast<int>(rng() % kSlots), random_tile(rng),
                        random_tile(rng)});
        start += kDim + (rng() % 3 == 0 ? rng() % 9 : 0);  // mostly back-to-back
    }
    tb.run(jobs, 0.0, 0);
}

// A background freeze storm over abutting and gapped runs.
template <class Model, int kSlots>
void scenario_stall_storm(uint32_t seed) {
    std::mt19937 rng(seed);
    ArrayTb<Model, kSlots> tb;
    std::vector<TileJob> jobs;
    uint64_t start = 0;
    for (int n = 0; n < 12; n++) {
        jobs.push_back({start, n % kSlots, random_tile(rng), random_tile(rng)});
        start += kDim + (n % 4 == 3 ? 5 : 0);
    }
    const Coverage cov = tb.run(jobs, 0.3, seed ^ 0xBEEFu);
    REQUIRE(cov.frozen_out_valid > 0);
    REQUIRE(cov.frozen_commit > 0);
}

// Forced freezes of one and three cycles at every commit cycle and tile boundary,
// alone and under a background storm.
template <class Model, int kSlots>
void scenario_boundary_freezes(uint32_t seed) {
    std::mt19937 rng(seed);
    std::vector<TileJob> jobs;
    uint64_t start = 0;
    for (int n = 0; n < 8; n++) {
        jobs.push_back({start, n % kSlots, random_tile(rng), random_tile(rng)});
        start += kDim + (n == 3 ? 3 : 0);
    }
    const std::set<uint64_t> forced = boundary_cycles(jobs);
    Coverage cov;
    for (int len : {1, 3}) {
        ArrayTb<Model, kSlots> tb;
        cov.add(tb.run(jobs, 0.0, 0, forced, len));
    }
    {
        ArrayTb<Model, kSlots> tb;
        cov.add(tb.run(jobs, 0.2, seed ^ 0xC0FFEEu, forced, 2));
    }
    REQUIRE(cov.frozen_commit > 0);
    REQUIRE(cov.frozen_row0 > 0);
}

// tensor_array.sv invariant 1: a frozen commit cycle moves the weight capture and row 0's
// capture to the same later edge — from idle, between abutting tiles, and with row 0's
// beat frozen as well. The plane carries garbage on every frozen cycle, so a capture that
// fires on a frozen edge, or a commit lost across the freeze, corrupts the tile.
template <class Model, int kSlots>
void scenario_frozen_commit(uint32_t seed) {
    std::mt19937 rng(seed);
    Coverage cov;
    for (int len = 1; len <= kLat + 1; len++) {
        INFO("freeze length " << len);
        {
            ArrayTb<Model, kSlots> tb;
            const uint64_t a0 = 2;
            cov.add(tb.run({{a0, kSlots - 1, random_tile(rng), random_tile(rng)}}, 0.0, 0,
                           {a0 + kInStage}, len));
        }
        {
            std::vector<TileJob> jobs;
            std::set<uint64_t> forced;
            for (int n = 0; n < 3; n++) {
                jobs.push_back({static_cast<uint64_t>(kDim * n), n % kSlots,
                                random_tile(rng), random_tile(rng)});
                forced.insert(static_cast<uint64_t>(kDim * n) + kInStage);
            }
            ArrayTb<Model, kSlots> tb;
            cov.add(tb.run(jobs, 0.0, 0, forced, len));
        }
        {
            ArrayTb<Model, kSlots> tb;
            const uint64_t a0 = 1;
            cov.add(tb.run({{a0, 0, random_tile(rng), random_tile(rng)}}, 0.0, 0,
                           {a0, a0 + kInStage}, len));
        }
    }
    REQUIRE(cov.frozen_commit > 0);
    REQUIRE(cov.frozen_row0 > 0);
}

// A single freeze of each length at every phase of an abutting pair and a gapped
// third tile — row-0 beat, commit cycle, mid-run, the seam, mid-tree and the drain —
// neither loses nor duplicates a row and never lets an output move.
template <class Model, int kSlots>
void scenario_freeze_phase_sweep(uint32_t seed) {
    std::mt19937 rng(seed);
    const std::vector<TileJob> jobs = {
        {0, 0, random_tile(rng), random_tile(rng)},
        {kDim, 1 % kSlots, random_tile(rng), random_tile(rng)},
        {3 * kDim + 2, 1 % kSlots, random_tile(rng), random_tile(rng)}};
    const uint64_t end = 4 * kDim + 2 + kLat + 1;
    Coverage cov;
    for (int len : {1, 2, kLat + 1}) {
        for (uint64_t phase = 0; phase <= end; phase++) {
            INFO("freeze of " << len << " at logical cycle " << phase);
            ArrayTb<Model, kSlots> tb;
            cov.add(tb.run(jobs, 0.0, 0, {phase}, len));
        }
    }
    REQUIRE(cov.frozen_commit > 0);
    REQUIRE(cov.frozen_row0 > 0);
    REQUIRE(cov.frozen_mid_tree > 0);
    REQUIRE(cov.frozen_out_valid > 0);
}

}  // namespace tensor_array_tb

#endif  // RTL_TB_TENSOR_ARRAY_TB_TENSOR_ARRAY_COMMON_H_
