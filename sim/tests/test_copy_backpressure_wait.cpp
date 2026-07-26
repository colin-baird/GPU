// Adversarial timing tests for the copy engine's ISSUE-SIDE surface, driven
// end-to-end through the full TimingModel (real frontend, scheduler, operand
// collector, engine, memory) -- the twins of test_tensor_backpressure.cpp and
// test_twait_wait_group.cpp.
//
// Two distinct scheduler mechanisms are under test:
//
//   * The COPY-FIFO occupancy gate (spec sec 4.3, "Copy-FIFO occupancy
//     accounting (WAIT_COPY_FIFO_FULL)"): a monotonic copy_issued_total_,
//     minus the engine's committed push counter, plus the committed FIFO
//     depth, blocked when the sum would overflow copy_fifo_depth. CPASYNC has
//     NO unit-busy poll and reserves NO writeback-bitmap slot -- the engine is
//     off-arbiter (spec sec 4.6.2/4.7), so this gate is its only backpressure.
//
//   * The CPWAIT wait_group(N) gate (spec sec 2.7.3, 4.3): the warp is held
//     while its own outstanding-COPY counter is strictly greater than the
//     zero-extended imm12, and issues once the counter is <=. imm12 = 0 is the
//     full drain, and its release means "the data is in the scratchpad" --
//     the counter is decremented by the engine's backward completion wire when
//     a descriptor's LAST scratchpad write commits (spec sec 4.6.2, 8).
//
// Observability (mirrors test_twait_wait_group.cpp's file header): TimingModel
// exposes no direct Scoreboard/CopyEngine read, so the counters are probed
// through genuine Stats/snapshot surfaces --
//   (a) Stats::copy_descriptors_completed  (+1 per completion),
//   (b) Stats::cpwait_stall_cycles         (scheduler scans held at a CPWAIT),
//   (c) Stats::copy_fifo_full_stall_cycles (issue refused by the FIFO gate),
//   (d) snapshot rest_reason == WAIT_CPWAIT / WAIT_COPY_FIFO_FULL.
// None is oracle-carried: a removed gate or a broken counter collapses every
// span the assertions below pin.

#include "catch.hpp"
#include "gpu_sim/config.h"
#include "gpu_sim/functional/functional_model.h"
#include "gpu_sim/isa.h"
#include "gpu_sim/stats.h"
#include "gpu_sim/timing/timing_model.h"
#include "rv32_encode.h"

#include <array>
#include <cstdint>
#include <optional>
#include <vector>

using namespace gpu_sim;

namespace {

// --- encoders (positional helpers come from rv32_encode.h) ------------------
// LUI is not in rv32_encode.h; this variant takes the pre-shifted 20-bit
// field, matching the local convention in test_tensor_stall_coincidence.cpp.
uint32_t LUI(uint32_t rd, uint32_t imm20) {
    return (imm20 << 12) | (rd << 7) | isa::OP_LUI;
}
uint32_t CPASYNC(uint32_t rs1_gsrc, uint32_t rs2_sdst) {
    return s_type(0, rs2_sdst, rs1_gsrc, isa::FUNCT3_CPASYNC, isa::OP_SHLD);
}
uint32_t CPSHAPE(uint32_t rs1_stride, uint32_t rs2_packed) {
    return s_type(0, rs2_packed, rs1_stride, isa::FUNCT3_CPSHAPE, isa::OP_SHLD);
}
uint32_t CPWAIT(int32_t threshold) {
    return i_type(threshold, 0, isa::FUNCT3_CPWAIT, 0, isa::OP_SHLD);
}
uint32_t SHLD(uint32_t rd, uint32_t rs1, int32_t imm) {
    return i_type(imm, rs1, isa::FUNCT3_SHW, rd, isa::OP_SHLD);
}

// The kernel-side GPU_CP_SHAPE_PACK, restated independently.
uint32_t pack_shape(uint32_t rows, uint32_t row_bytes, uint32_t mode) {
    return ((mode & 0xFu) << 28) | ((rows & 0xFFFu) << 16) |
           (row_bytes & 0xFFFFu);
}

// Source region for every descriptor below: well inside the default 64 MB
// external memory and 128-B aligned, so the covering-line count is exactly
// row_bytes / 128 per row and no descriptor ever faults.
constexpr uint32_t kSrcBase = 0x00010000;
constexpr uint32_t kRowBytes = 128;

struct CopyFixture {
    SimConfig config;
    FunctionalModel model;
    Stats stats;

    explicit CopyFixture(uint32_t num_warps = 1, uint32_t copy_fifo_depth = 16)
        : config(), model(config) {
        config.num_warps = num_warps;
        config.start_pc = 0;
        config.instruction_buffer_depth = 3;
        config.copy_fifo_depth = copy_fifo_depth;
        config.validate();
        model = FunctionalModel(config);
    }

    void load_program(const std::vector<uint32_t>& instructions) {
        for (size_t i = 0; i < instructions.size(); ++i) {
            model.instruction_memory().write(static_cast<uint32_t>(i),
                                             instructions[i]);
        }
        model.init_kernel(config);
    }
};

// A program prologue that materializes the descriptor operands:
//   x1 = kSrcBase (global source G), x2 = 0 (scratchpad destination D),
//   x3 = kRowBytes (stride S), x4 = packed shape.
std::vector<uint32_t> prologue(uint32_t rows) {
    std::vector<uint32_t> p;
    p.push_back(LUI(1, kSrcBase >> 12));
    p.push_back(ADDI(2, 0, 0));
    p.push_back(ADDI(3, 0, static_cast<int32_t>(kRowBytes)));
    const uint32_t packed = pack_shape(rows, kRowBytes, /*LINEAR=*/0);
    // packed has mode 0 and rows < 4096, so the value is
    // (rows << 16) | kRowBytes -- representable as LUI + ADDI.
    p.push_back(LUI(4, packed >> 12));
    p.push_back(ADDI(4, 4, static_cast<int32_t>(packed & 0xFFFu)));
    p.push_back(CPSHAPE(3, 4));
    return p;
}

struct CycleRecord {
    uint64_t cycle = 0;
    uint64_t copy_descriptors_completed = 0;
    std::array<WarpRestReason, MAX_WARPS> rest_reason{};
};

struct RunResult {
    std::vector<CycleRecord> history;
    bool completed = false;
};

RunResult run_and_record(SimConfig& config, FunctionalModel& model, Stats& stats,
                          uint64_t max_cycles) {
    TimingModel timing(config, model, stats);
    RunResult result;
    for (;;) {
        const bool cont = timing.tick();
        CycleRecord rec;
        rec.cycle = timing.cycle_count();
        rec.copy_descriptors_completed = stats.copy_descriptors_completed;
        if (const auto& snap = timing.current_cycle_snapshot()) {
            for (uint32_t w = 0; w < config.num_warps; ++w) {
                rec.rest_reason[w] = snap->warps[w].rest_reason;
            }
        }
        result.history.push_back(rec);
        if (!cont) {
            result.completed = true;
            break;
        }
        if (rec.cycle >= max_cycles) break;
    }
    return result;
}

uint64_t count_reason(const RunResult& r, uint32_t warp, WarpRestReason reason) {
    uint64_t n = 0;
    for (const auto& rec : r.history) {
        if (rec.rest_reason[warp] == reason) ++n;
    }
    return n;
}

std::vector<uint64_t> completion_cycles(const RunResult& r) {
    std::vector<uint64_t> out;
    uint64_t prev = 0;
    for (const auto& rec : r.history) {
        if (rec.copy_descriptors_completed > prev) out.push_back(rec.cycle);
        prev = rec.copy_descriptors_completed;
    }
    return out;
}

// One past the LAST cycle warp `w` is observed at `reason` -- the cycle it
// actually issued past the gate (the "last + 1" instrument the tensor tests
// use, robust against FETCH masking mid-span).
std::optional<uint64_t> release_cycle(const RunResult& r, uint32_t warp,
                                      WarpRestReason reason) {
    std::optional<uint64_t> last;
    for (const auto& rec : r.history) {
        if (rec.rest_reason[warp] == reason) last = rec.cycle;
    }
    if (!last.has_value()) return std::nullopt;
    return *last + 1;
}

}  // namespace

// ---------------------------------------------------------------------------
// CLAIM 1: `CPWAIT 0` is a full drain -- the warp is held until every
// descriptor it enqueued has had its LAST scratchpad write commit (spec sec
// 2.7.3), and the release strictly FOLLOWS the last completion.
//
// The falsifier is a gate keyed on the wrong event: a CPWAIT released when
// the last DRAM response arrived (rather than when the row write committed)
// would release one cycle EARLY, and one keyed on FIFO emptiness would
// release before the counter drained at all.
// ---------------------------------------------------------------------------
TEST_CASE("CopyBackpressure: CPWAIT 0 releases only after the last descriptor "
          "completes",
          "[copy][cpwait]") {
    CopyFixture f;
    std::vector<uint32_t> prog = prologue(/*rows=*/4);
    prog.push_back(CPASYNC(1, 2));
    prog.push_back(CPWAIT(0));
    prog.push_back(ECALL());
    f.load_program(prog);

    const auto r = run_and_record(f.config, f.model, f.stats, 4000);
    REQUIRE(r.completed);
    CHECK(f.stats.copy_descriptors_completed == 1);
    CHECK(f.stats.copy_rows_written == 4);
    CHECK(f.stats.copy_line_reads == 4);

    // The gate genuinely engaged.
    CHECK(f.stats.cpwait_stall_cycles > 0);
    const auto held = count_reason(r, 0, WarpRestReason::WAIT_CPWAIT);
    CHECK(held > 0);

    const auto completions = completion_cycles(r);
    REQUIRE(completions.size() == 1);
    const auto release = release_cycle(r, 0, WarpRestReason::WAIT_CPWAIT);
    REQUIRE(release.has_value());
    // Release strictly after the completion: the counter decrement is staged
    // by the engine's commit() and observed by the scheduler the NEXT cycle.
    CHECK(*release > completions[0]);
}

// ---------------------------------------------------------------------------
// CLAIM 2: `CPWAIT N` for N > 0 is a genuine wait_group threshold, not a
// disguised full drain. With three descriptors enqueued, `CPWAIT 2` must
// release after the FIRST completes (counter 3 -> 2), strictly before the
// third does; `CPWAIT 0` on the same program waits for all three.
//
// This is the claim the spec's in-order-completion RTL obligation exists to
// protect: an engine that retired descriptors out of arrival order would
// still satisfy the counter arithmetic while releasing on the wrong data.
// ---------------------------------------------------------------------------
TEST_CASE("CopyBackpressure: CPWAIT N releases at the threshold, not at zero",
          "[copy][cpwait]") {
    auto build = [](int32_t threshold) {
        std::vector<uint32_t> prog = prologue(/*rows=*/4);
        prog.push_back(CPASYNC(1, 2));
        prog.push_back(CPASYNC(1, 2));
        prog.push_back(CPASYNC(1, 2));
        prog.push_back(CPWAIT(threshold));
        prog.push_back(ECALL());
        return prog;
    };

    CopyFixture f2;
    f2.load_program(build(2));
    const auto r2 = run_and_record(f2.config, f2.model, f2.stats, 6000);
    REQUIRE(r2.completed);
    REQUIRE(f2.stats.copy_descriptors_completed == 3);
    const auto c2 = completion_cycles(r2);
    REQUIRE(c2.size() == 3);
    const auto rel2 = release_cycle(r2, 0, WarpRestReason::WAIT_CPWAIT);
    REQUIRE(rel2.has_value());
    CHECK(*rel2 > c2[0]);   // released after the FIRST completion ...
    CHECK(*rel2 <= c2[2]);  // ... and no later than the last.

    CopyFixture f0;
    f0.load_program(build(0));
    const auto r0 = run_and_record(f0.config, f0.model, f0.stats, 6000);
    REQUIRE(r0.completed);
    REQUIRE(f0.stats.copy_descriptors_completed == 3);
    const auto c0 = completion_cycles(r0);
    REQUIRE(c0.size() == 3);
    const auto rel0 = release_cycle(r0, 0, WarpRestReason::WAIT_CPWAIT);
    REQUIRE(rel0.has_value());
    CHECK(*rel0 > c0[2]);

    // The threshold form must wait strictly less than the full drain, on
    // otherwise identical programs.
    CHECK(f2.stats.cpwait_stall_cycles < f0.stats.cpwait_stall_cycles);
}

// ---------------------------------------------------------------------------
// CLAIM 3: `CPWAIT` observes only the ISSUING warp's counter (spec sec 2.7.3
// "Per-warp only"). Warp 1's outstanding descriptors must not hold warp 0 at
// its own `CPWAIT 0`.
//
// A shared/global counter would make warp 0's wait depend on warp 1's traffic;
// this program gives warp 1 eight rows' worth of work against warp 0's one, so
// a shared counter would show up as a much longer warp-0 hold.
// ---------------------------------------------------------------------------
TEST_CASE("CopyBackpressure: CPWAIT is per-warp -- a sibling's copies do not "
          "hold it",
          "[copy][cpwait]") {
    // Warp 0 runs the short block, warp 1 the long one; both start at pc 0 and
    // branch on the warp id.
    CopyFixture f(/*num_warps=*/2);
    std::vector<uint32_t> prog;
    // x10 = warp id; branch to the long block if nonzero.
    prog.push_back(CSRRS(10, isa::CSR_WARP_ID));
    const size_t branch_idx = prog.size();
    prog.push_back(0);  // placeholder BNE x10, x0, long_block

    // --- short block (warp 0): one 1-row descriptor, then CPWAIT 0 ---
    {
        const auto pro = prologue(/*rows=*/1);
        prog.insert(prog.end(), pro.begin(), pro.end());
        prog.push_back(CPASYNC(1, 2));
        prog.push_back(CPWAIT(0));
        prog.push_back(ECALL());
    }
    const size_t long_block = prog.size();
    prog[branch_idx] = BNE(10, 0,
                           static_cast<int32_t>((static_cast<int64_t>(long_block) -
                                                 static_cast<int64_t>(branch_idx)) * 4));
    // --- long block (warp 1): four 8-row descriptors, then CPWAIT 0 ---
    {
        const auto pro = prologue(/*rows=*/8);
        prog.insert(prog.end(), pro.begin(), pro.end());
        for (int i = 0; i < 4; ++i) prog.push_back(CPASYNC(1, 2));
        prog.push_back(CPWAIT(0));
        prog.push_back(ECALL());
    }
    f.load_program(prog);

    const auto r = run_and_record(f.config, f.model, f.stats, 20000);
    REQUIRE(r.completed);
    CHECK(f.stats.copy_descriptors_completed == 5);
    CHECK(f.stats.copy_rows_written == 1 + 4 * 8);

    const auto w0_held = count_reason(r, 0, WarpRestReason::WAIT_CPWAIT);
    const auto w1_held = count_reason(r, 1, WarpRestReason::WAIT_CPWAIT);
    // Warp 0's single-row descriptor drains in a handful of cycles; warp 1
    // waits out 32 rows behind it. If the counter were shared, warp 0 would
    // be held at least as long as warp 1.
    CHECK(w0_held > 0);
    CHECK(w1_held > 0);
    CHECK(w0_held < w1_held);
}

// ---------------------------------------------------------------------------
// CLAIM 4: the COPY-FIFO occupancy gate is the engine's only issue
// backpressure (spec sec 4.3). A warp issuing back-to-back CPASYNCs against a
// shallow copy_fifo_depth is refused with WAIT_COPY_FIFO_FULL, and every
// descriptor still completes -- the gate throttles, it never drops.
//
// The falsifier is a missing gate: with copy_fifo_depth = 2 and a burst of
// eight descriptors, an ungated scheduler would push past the FIFO's capacity
// (the engine's accept() asserts on overflow, so the run would abort in a
// debug build and silently corrupt the queue otherwise).
// ---------------------------------------------------------------------------
TEST_CASE("CopyBackpressure: a shallow copy FIFO throttles issue with "
          "WAIT_COPY_FIFO_FULL and drops nothing",
          "[copy][backpressure]") {
    constexpr int kDescriptors = 8;
    CopyFixture f(/*num_warps=*/1, /*copy_fifo_depth=*/2);
    std::vector<uint32_t> prog = prologue(/*rows=*/4);
    for (int i = 0; i < kDescriptors; ++i) prog.push_back(CPASYNC(1, 2));
    prog.push_back(CPWAIT(0));
    prog.push_back(ECALL());
    f.load_program(prog);

    const auto r = run_and_record(f.config, f.model, f.stats, 20000);
    REQUIRE(r.completed);
    CHECK(f.stats.copy_descriptors_completed == kDescriptors);
    CHECK(f.stats.copy_rows_written == 4 * kDescriptors);
    CHECK(f.stats.copy_fifo_full_stall_cycles > 0);
    CHECK(count_reason(r, 0, WarpRestReason::WAIT_COPY_FIFO_FULL) > 0);

    // The deep-FIFO control: the same program with a FIFO deep enough for the
    // whole burst never engages the gate, so the counter above is genuinely
    // measuring the shallow FIFO and not some unrelated stall.
    CopyFixture deep(/*num_warps=*/1, /*copy_fifo_depth=*/16);
    std::vector<uint32_t> prog2 = prologue(/*rows=*/4);
    for (int i = 0; i < kDescriptors; ++i) prog2.push_back(CPASYNC(1, 2));
    prog2.push_back(CPWAIT(0));
    prog2.push_back(ECALL());
    deep.load_program(prog2);
    const auto r2 = run_and_record(deep.config, deep.model, deep.stats, 20000);
    REQUIRE(r2.completed);
    CHECK(deep.stats.copy_descriptors_completed == kDescriptors);
    CHECK(deep.stats.copy_fifo_full_stall_cycles == 0);
    CHECK(count_reason(r2, 0, WarpRestReason::WAIT_COPY_FIFO_FULL) == 0);
}

// ---------------------------------------------------------------------------
// CLAIM 5: CPSHAPE is an ordinary ALU-path op and CPWAIT is issue-consumed --
// neither engages the engine, so a program with no CPASYNC leaves every copy
// counter at zero and the pipeline drains normally (the inertness property
// spec sec 4.6.2 relies on for the "engine provably unused" gate).
// ---------------------------------------------------------------------------
TEST_CASE("CopyBackpressure: CPSHAPE and CPWAIT alone engage no engine work",
          "[copy][backpressure]") {
    CopyFixture f;
    std::vector<uint32_t> prog = prologue(/*rows=*/4);
    prog.push_back(CPWAIT(0));   // counter already 0 -> issues immediately
    prog.push_back(CPWAIT(3));
    prog.push_back(SHLD(5, 0, 0));
    prog.push_back(ECALL());
    f.load_program(prog);

    const auto r = run_and_record(f.config, f.model, f.stats, 2000);
    REQUIRE(r.completed);
    CHECK(f.stats.copy_descriptors_completed == 0);
    CHECK(f.stats.copy_rows_written == 0);
    CHECK(f.stats.copy_line_reads == 0);
    CHECK(f.stats.copy_engine_busy_cycles == 0);
    CHECK(f.stats.copy_mem_wait_cycles == 0);
    CHECK(f.stats.cpwait_stall_cycles == 0);
    CHECK(f.stats.copy_fifo_full_stall_cycles == 0);
    CHECK(f.stats.copy_write_port_blocked_shst_cycles == 0);
    CHECK(count_reason(r, 0, WarpRestReason::WAIT_CPWAIT) == 0);
    // The SHLD still retired, so the pipeline really did run.
    CHECK(f.stats.shared_mem_loads == 1);
}

// ---------------------------------------------------------------------------
// CLAIM 6: the panic-flush compensation (spec sec 4.6.2, "the panic flush
// compensates the outstanding-copy counter for any CPASYNC squashed in the
// issue->accept travel window"). A kernel that faults with descriptors in
// flight must still reach DONE: without the compensation the leaked counter
// keeps copy_counters_drained() false and the drain falls back to the
// MAX_DRAIN_CYCLES escape hatch.
//
// The program issues a burst of CPASYNCs and then EBREAKs, so the panic
// cascade fires with the scheduler's and the operand collector's committed
// output slots both plausibly holding a squashed CPASYNC.
// ---------------------------------------------------------------------------
TEST_CASE("CopyBackpressure: a panic with descriptors in flight still drains",
          "[copy][backpressure][panic]") {
    CopyFixture f;
    std::vector<uint32_t> prog = prologue(/*rows=*/8);
    for (int i = 0; i < 6; ++i) prog.push_back(CPASYNC(1, 2));
    prog.push_back(ADDI(31, 0, 0x2A));  // r31 = software panic cause
    prog.push_back(EBREAK());
    prog.push_back(ECALL());
    f.load_program(prog);

    // The panic drain's escape hatch is far above any legitimate drain, so a
    // run that terminates well inside this budget proves quiescence was
    // DETECTED rather than timed out.
    const auto r = run_and_record(f.config, f.model, f.stats, 20000);
    CHECK(r.completed);
    CHECK(f.model.is_panicked());
}
