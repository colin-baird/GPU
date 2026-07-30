// tb_tensor_array_tmem — cluster verification of the shipped systolic array
// wired into the Tensor Memory unit (harness top:
// tb_top_tensor_array_tmem.sv). This is the "wire it as the destination"
// deliverable: tensor_array produces RAW product tiles, tensor_mem accumulates
// them, and the two together must reproduce the sim's TMMA semantics AND the
// architectural completion constant.
//
// Oracle: gpu_sim::execute_tmma_tile() accumulated into a
// gpu_sim::FunctionalTensorMemory, read back afterwards through the DUT's own
// TMEMRD port.
//
// Timing reference (the load-bearing cross-check): a tile whose weight stream
// starts at logical cycle S has its last output row commit — acc_commit_last_q
// — at S + 54, which is exactly the sim's
// TensorUnit::tmma_completion_offset() = array_dim + array_latency() +
// tmem_rmw_pipeline_depth = 16 + 35 + 3 at the shipped constants (spec §4.6.1).
//
// The C++ harness plays the future orchestrator: it owns the tile schedule, so
// it supplies each cycle's TMEM row base / column half, and it computes the
// §4.3 TMEMRD parity issue-gate's two-cycle-ahead drain parity from that same
// schedule — tensor_mem publishes no such lookahead, by design. Gate-obeying
// TMEMRD traffic must never see rd_stall; a deliberately gate-violating arm is
// the control that proves the check has teeth.
#include "catch.hpp"

#include "Vtb_top_tensor_array_tmem.h"
#include "verilated.h"

#include "gpu_sim/functional/alu.h"
#include "gpu_sim/functional/tensor_memory.h"
#include "gpu_sim/types.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <map>
#include <random>
#include <vector>

namespace {

constexpr int kDim = static_cast<int>(gpu_sim::TENSOR_ARRAY_DIM); // 16
constexpr int kCols = static_cast<int>(gpu_sim::TMEM_BANKS);      // 32
constexpr int kMacPipe = 3;                    // tensor_pe.sv MAC pipeline
constexpr int kLat = 2 * kDim + kMacPipe;      // array entry -> commit (35)
constexpr int kRmwPipe = 3;                    // tensor_mem RMW depth
// tmma_completion_offset(): S -> the cycle the tile's last TMEM write is
// presented (and its completion fires).
constexpr int kCompletionOffset = kDim + kLat + kRmwPipe; // 54
constexpr uint32_t kRows = 512;

using Tile8 = std::array<std::array<int8_t, gpu_sim::TENSOR_ARRAY_DIM>,
                         gpu_sim::TENSOR_ARRAY_DIM>;
using Half16 = std::array<int32_t, 16>;
using Row32 = std::array<uint32_t, 32>;

struct TileJob {
    uint64_t w_start = 0; // logical cycle of weight beat 0
    uint32_t tmem_base = 0;
    bool half = false;
    Tile8 a{};
    Tile8 b{};
};

struct BeatIn {
    bool w_valid = false;
    std::array<int8_t, gpu_sim::TENSOR_ARRAY_DIM> w_row{};
    bool a_valid = false;
    std::array<int8_t, gpu_sim::TENSOR_ARRAY_DIM> a_row{};
};

struct AccMeta {
    uint32_t base = 0;
    bool half = false;
    uint32_t row = 0;
};

struct PendingWrite {
    uint32_t row = 0;
    bool half = false;
    Half16 vals{};
};

enum class RdMode { kNone, kGated, kUngated };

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

uint32_t seed_from_env() {
    const char* env = std::getenv("RTL_TB_SEED");
    return env != nullptr ? static_cast<uint32_t>(std::atoi(env)) : uint32_t{0xC1U};
}

struct ClusterTb {
    Vtb_top_tensor_array_tmem dut;
    gpu_sim::FunctionalTensorMemory ref{kRows};
    uint64_t lc = 0;
    int rd_stall_seen = 0;
    int rd_grant_seen = 0;
    std::map<uint64_t, uint64_t> commit_last_cycle; // w_start -> observed cycle

    ClusterTb() {
        dut.rst_n = 0;
        dut.stall = 0;
        dut.w_row_valid_q = 0;
        dut.a_row_valid_q = 0;
        dut.rd_valid_q = 0;
        dut.acc_row_base_q = 0;
        dut.acc_half_sel_q = 0;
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

    // Drive one set of jobs, optionally with stall injection and TMEMRD
    // traffic. Returns when every write has landed.
    void run(const std::vector<TileJob>& jobs, double stall_prob,
             uint32_t stall_seed, RdMode rd_mode) {
        std::map<uint64_t, BeatIn> inputs;
        std::map<uint64_t, AccMeta> acc_meta;         // exit cycle -> row/base/half
        std::map<uint64_t, PendingWrite> pending;     // presentation cycle -> write
        std::map<uint64_t, bool> exp_commit;          // presentation cycle -> last
        std::vector<uint32_t> quiet_rows;             // fully drained rows
        std::map<uint64_t, uint32_t> quiet_from;      // cycle -> rows valid to read
        uint64_t last_cycle = kCompletionOffset + 8;

        for (const TileJob& job : jobs) {
            const auto c = gpu_sim::execute_tmma_tile(job.a, job.b);
            for (int k = 0; k < kDim; k++) {
                inputs[job.w_start + k].w_valid = true;
                inputs[job.w_start + k].w_row = job.b[k];
            }
            for (int i = 0; i < kDim; i++) {
                const uint64_t a_cycle = job.w_start + 1 + i;
                inputs[a_cycle].a_valid = true;
                inputs[a_cycle].a_row = job.a[i];

                const uint64_t exit_cycle = a_cycle + kLat;
                const uint32_t row = job.tmem_base + static_cast<uint32_t>(i);
                acc_meta[exit_cycle] = {job.tmem_base, job.half, row};

                const uint64_t present = exit_cycle + kRmwPipe;
                PendingWrite pw;
                pw.row = row;
                pw.half = job.half;
                for (int j = 0; j < kDim; j++) {
                    pw.vals[j] = c[i][j];
                }
                REQUIRE(pending.find(present) == pending.end());
                pending[present] = pw;
                exp_commit[present] = (i == kDim - 1);
                last_cycle = std::max(last_cycle, present + 8);
            }
            // Rows of this job may be read once its last write has landed.
            quiet_from[job.w_start + kCompletionOffset + 1] = job.tmem_base;
        }

        // The orchestrator's two-cycle-ahead view of the drain read parity.
        auto acc_parity_at = [&](uint64_t cyc, bool& active) {
            const auto it = acc_meta.find(cyc);
            active = it != acc_meta.end();
            return active ? (it->second.row & 1u) : 0u;
        };

        std::mt19937 rng(stall_seed);
        std::uniform_real_distribution<double> unif(0.0, 1.0);
        std::map<uint64_t, uint32_t> rd_plan; // cycle -> row to request
        bool held_rd_valid = false;
        uint32_t held_rd_row = 0;

        for (uint64_t t = lc; t <= last_cycle; t++) {
            // Writes presented at t-1 are visible to reads accepted at t.
            const auto pw = pending.find(t == 0 ? 0 : t - 1);
            if (t > 0 && pw != pending.end()) {
                ref.accumulate_half(pw->second.row, pw->second.half,
                                    pw->second.vals.data());
            }
            const auto qf = quiet_from.find(t);
            if (qf != quiet_from.end()) {
                for (int i = 0; i < kDim; i++) {
                    quiet_rows.push_back(qf->second + static_cast<uint32_t>(i));
                }
            }

            // Plan the request that will be PRESENTED two cycles from now,
            // using only the schedule — exactly what the issue gate has.
            if (rd_mode != RdMode::kNone && !held_rd_valid && !quiet_rows.empty()) {
                bool active = false;
                const uint32_t par = acc_parity_at(t + 2, active);
                const uint32_t pick = quiet_rows[rng() % quiet_rows.size()];
                bool ok = false;
                uint32_t row = pick;
                if (!active) {
                    ok = true;
                } else if (rd_mode == RdMode::kGated) {
                    // Choose the opposite parity; the gate would defer
                    // anything else.
                    row = (pick & ~1u) | (par ^ 1u);
                    ok = std::find(quiet_rows.begin(), quiet_rows.end(), row)
                         != quiet_rows.end();
                } else {
                    // Control arm: deliberately collide with the drain parity.
                    row = (pick & ~1u) | par;
                    ok = std::find(quiet_rows.begin(), quiet_rows.end(), row)
                         != quiet_rows.end();
                }
                if (ok) {
                    rd_plan[t + 2] = row;
                }
            }

            // Drive logical cycle t.
            const auto in_it = inputs.find(t);
            const BeatIn beat = in_it != inputs.end() ? in_it->second : BeatIn{};
            dut.w_row_valid_q = beat.w_valid ? 1 : 0;
            dut.a_row_valid_q = beat.a_valid ? 1 : 0;
            pack_row(beat.w_row, dut.w_row_data_q);
            pack_row(beat.a_row, dut.a_row_data_q);
            const auto meta_it = acc_meta.find(t);
            if (meta_it != acc_meta.end()) {
                dut.acc_row_base_q = static_cast<uint16_t>(meta_it->second.base);
                dut.acc_half_sel_q = meta_it->second.half ? 1 : 0;
            }
            // A denied request is HELD stable until accepted (driver contract).
            const auto plan_it = rd_plan.find(t);
            bool want_rd = held_rd_valid;
            uint32_t rd_row = held_rd_row;
            if (!want_rd && plan_it != rd_plan.end()) {
                want_rd = true;
                rd_row = plan_it->second;
            }
            dut.rd_valid_q = want_rd ? 1 : 0;
            dut.rd_row_q = want_rd ? static_cast<uint16_t>(rd_row) : 0;

            // Stall storm: the same bundle is re-presented until accepted.
            bool granted = false;
            for (;;) {
                const bool stalled = stall_prob > 0.0 && unif(rng) < stall_prob;
                dut.stall = stalled ? 1 : 0;
                dut.clk = 0;
                dut.eval();
                if (!stalled) {
                    if (want_rd && dut.rd_stall != 0) {
                        rd_stall_seen++;
                    } else if (want_rd) {
                        granted = true;
                        rd_grant_seen++;
                    }
                }
                dut.clk = 1;
                dut.eval();
                if (!stalled) {
                    break;
                }
            }
            if (rd_mode == RdMode::kGated && want_rd) {
                INFO("logical cycle " << t << " row " << rd_row);
                REQUIRE(granted); // the never-loses invariant
            }
            held_rd_valid = want_rd && !granted;
            held_rd_row = rd_row;

            // Outputs sampled after the edge are those of logical cycle t+1.
            const uint64_t obs = t + 1;
            const auto ec = exp_commit.find(obs);
            INFO("logical cycle " << obs);
            REQUIRE((dut.acc_commit_valid_q != 0) == (ec != exp_commit.end()));
            if (ec != exp_commit.end()) {
                REQUIRE((dut.acc_commit_last_q != 0) == ec->second);
                if (ec->second) {
                    commit_last_cycle[obs - kCompletionOffset] = obs;
                }
            }
            if (granted) {
                // Data lands two accepted cycles later; the value is the RAM
                // content as of this accepted cycle, i.e. every write
                // presented at t-1 or earlier — exactly what `ref` holds now.
                rd_expect_[t + 2] = ref.read_row(rd_row);
            }
            const auto re = rd_expect_.find(obs);
            REQUIRE((dut.rd_data_valid_q != 0) == (re != rd_expect_.end()));
            if (re != rd_expect_.end()) {
                for (int c = 0; c < kCols; c++) {
                    INFO("column " << c);
                    REQUIRE(dut.rd_data_q[c] == re->second[c]);
                }
            }
        }
        lc = last_cycle + 1;
        dut.rd_valid_q = 0;
        dut.w_row_valid_q = 0;
        dut.a_row_valid_q = 0;
    }

    // Read one row back through the TMEMRD port with the unit otherwise idle.
    Row32 read_row(uint32_t row) {
        dut.rd_valid_q = 1;
        dut.rd_row_q = static_cast<uint16_t>(row);
        dut.stall = 0;
        dut.clk = 0;
        dut.eval();
        REQUIRE(dut.rd_stall == 0);
        dut.clk = 1;
        dut.eval();
        dut.rd_valid_q = 0;
        tick();
        Row32 out{};
        REQUIRE(dut.rd_data_valid_q != 0);
        for (int c = 0; c < kCols; c++) {
            out[c] = dut.rd_data_q[c];
        }
        tick();
        return out;
    }

    void check_rows(const std::vector<uint32_t>& rows) {
        for (uint32_t r : rows) {
            INFO("row " << r);
            const Row32 got = read_row(r);
            const Row32 want = ref.read_row(r);
            for (int c = 0; c < kCols; c++) {
                INFO("column " << c);
                REQUIRE(got[c] == want[c]);
            }
        }
    }

    std::map<uint64_t, Row32> rd_expect_;
};

// Build a schedule of back-to-back tiles: chained same-base tiles (which must
// accumulate) plus distinct bases, over both column halves.
std::vector<TileJob> make_jobs(std::mt19937& rng, int count) {
    std::vector<TileJob> jobs;
    uint64_t start = 0;
    for (int n = 0; n < count; n++) {
        TileJob job;
        job.w_start = start;
        // n/2 alternates the base every two tiles, so consecutive pairs chain
        // into the SAME rows (accumulation) and pairs differ (distinct bases).
        job.tmem_base = 64 + static_cast<uint32_t>((n / 2) % 4) * 16;
        job.half = (n % 2) != 0;
        job.a = random_tile(rng);
        job.b = random_tile(rng);
        jobs.push_back(job);
        start += kDim; // the array's bubble-free cadence
    }
    return jobs;
}

// The read-traffic arms need every base used exactly once, so a row that has
// become quiet stays quiet: a TMEMRD of a row with a write in flight would be
// a same-address read-during-write, UNDEFINED on the target M10K.
std::vector<TileJob> make_distinct_jobs(std::mt19937& rng, int count) {
    std::vector<TileJob> jobs;
    uint64_t start = 0;
    for (int n = 0; n < count; n++) {
        TileJob job;
        job.w_start = start;
        job.tmem_base = 64 + static_cast<uint32_t>(n) * 16;
        job.half = (n % 2) != 0;
        job.a = random_tile(rng);
        job.b = random_tile(rng);
        jobs.push_back(job);
        start += kDim;
    }
    return jobs;
}

std::vector<uint32_t> touched_rows(const std::vector<TileJob>& jobs) {
    std::vector<uint32_t> rows;
    for (const TileJob& job : jobs) {
        for (int i = 0; i < kDim; i++) {
            const uint32_t r = job.tmem_base + static_cast<uint32_t>(i);
            if (std::find(rows.begin(), rows.end(), r) == rows.end()) {
                rows.push_back(r);
            }
        }
    }
    return rows;
}

} // namespace

TEST_CASE("Cluster: array rows accumulate into TMEM and commit at S+54",
          "[rtl][tensor]") {
    std::mt19937 rng(21);
    ClusterTb tb;
    const std::vector<TileJob> jobs = make_jobs(rng, 8);
    tb.run(jobs, 0.0, 0, RdMode::kNone);
    tb.check_rows(touched_rows(jobs));

    // The S+54 alignment, per tile: acc_commit_last_q fires exactly
    // tmma_completion_offset() accepted cycles after the weight stream start.
    REQUIRE(tb.commit_last_cycle.size() == jobs.size());
    for (const TileJob& job : jobs) {
        INFO("tile at S=" << job.w_start);
        const auto it = tb.commit_last_cycle.find(job.w_start);
        REQUIRE(it != tb.commit_last_cycle.end());
        REQUIRE(it->second - job.w_start == kCompletionOffset);
    }
}

TEST_CASE("Cluster: stall storms preserve values and the S+54 alignment",
          "[rtl][tensor]") {
    const uint32_t seed = seed_from_env();
    std::mt19937 rng(seed);
    ClusterTb tb;
    const std::vector<TileJob> jobs = make_jobs(rng, 6);
    tb.run(jobs, 0.3, seed ^ 0x99u, RdMode::kNone);
    tb.check_rows(touched_rows(jobs));
    for (const TileJob& job : jobs) {
        INFO("tile at S=" << job.w_start);
        REQUIRE(tb.commit_last_cycle.at(job.w_start) - job.w_start
                == kCompletionOffset);
    }
}

TEST_CASE("Cluster: gate-obeying TMEMRD traffic never loses arbitration",
          "[rtl][tensor]") {
    const uint32_t seed = seed_from_env();
    std::mt19937 rng(seed ^ 0x1234u);
    ClusterTb tb;
    const std::vector<TileJob> jobs = make_distinct_jobs(rng, 10);
    // Reads are planned two cycles ahead from the harness's own drain
    // schedule, exactly as the §4.3 issue gate does: rd_stall must never fire.
    tb.run(jobs, 0.2, seed ^ 0x77u, RdMode::kGated);
    REQUIRE(tb.rd_stall_seen == 0);
    REQUIRE(tb.rd_grant_seen > 100); // the invariant must not hold vacuously
    tb.check_rows(touched_rows(jobs));
}

TEST_CASE("Cluster: gate-violating TMEMRD traffic does lose arbitration",
          "[rtl][tensor]") {
    std::mt19937 rng(23);
    ClusterTb tb;
    const std::vector<TileJob> jobs = make_distinct_jobs(rng, 10);
    // The control for the test above: aim every read at the parity the drain
    // is about to read. The arbiter must deny at least one.
    tb.run(jobs, 0.0, 0x31u, RdMode::kUngated);
    REQUIRE(tb.rd_stall_seen > 0);
    tb.check_rows(touched_rows(jobs));
}
