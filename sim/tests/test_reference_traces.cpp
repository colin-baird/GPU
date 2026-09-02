// Comparison of the clean-room hand-calculated reference traces
// (resources/timing_reference_traces.md) against the actual timing model.
//
// Each scenario's EXPECTED values come only from the reference doc (derived
// from the spec). The CHECKs here measure the ACTUAL simulator behaviour and
// compare. Where the reference flagged a sub-cycle ambiguity, the relevant
// quantity is captured/reported rather than hard-asserted, and the robust
// (P1-independent) invariant is the REQUIRE.
//
// Cycle-axis note (spec sec 4.3/4.7; the reference doc's P1): every absolute
// cycle in the reference is anchored on an instruction's ELIG cycle E -- the
// evaluation whose verdict the issue stage's SELECT rank consumes. The stage
// is three ranks deep: ELIG @E -> SELECT (the pick, the pop, the scoreboard
// set) @E+1 -> ACT @E+2 -> the issue face / operand collect @E+3 -> UNIT
// ACCEPT @E+4. A WritebackEntry stamps issue_cycle at that unit accept, so
// every stamp below is E + 4 and stamp *differences* between two ops equal
// their ELIG differences exactly. The stamped span commit_cycle - issue_cycle
// is the unit's own datapath depth measured from its accept (ALU 4), which
// the issue stage's depth does not touch.

#include "catch.hpp"

#include "gpu_sim/config.h"
#include "gpu_sim/decoder.h"
#include "gpu_sim/functional/functional_model.h"
#include "gpu_sim/isa.h"
#include "gpu_sim/stats.h"
#include "gpu_sim/timing/timing_model.h"
#include "gpu_sim/timing/timing_trace.h"
#include "rv32_encode.h"

#include <cstdint>
#include <optional>
#include <vector>

using namespace gpu_sim;

namespace {

// ---- file-local encoders (shared positional/mnemonic ones come from
// rv32_encode.h); these are the tensor + SLT helpers this file needs -----------
// TMMA.LO rd_field(b_base), rs1(a_base), imm12(tmem_row) -- mirrors
// test_tensor_orchestrator.cpp's encoder. x0/x0 is a valid (all-zero) SMEM
// address pair; Group E only probes timing, not tile contents.
uint32_t TMMA_LO(uint32_t b_base_field, uint32_t a_base, int32_t tmem_row) {
    return i_type(tmem_row, a_base, isa::FUNCT3_TMMA_LO, b_base_field, isa::OP_TENSOR);
}
uint32_t TMEMRD(uint32_t rd, int32_t tmem_row) {
    return i_type(tmem_row, 0, isa::FUNCT3_TMEMRD, rd, isa::OP_TENSOR);
}
uint32_t TWAIT() { return i_type(0, 0, isa::FUNCT3_TWAIT, 0, isa::OP_TENSOR); }
// SLT rd,rs1,rs2: rd = (rs1 < rs2) ? 1 : 0 (signed). Used by F5's dependency-
// free trip-count init (spec sec 2.2's base RV32I encoding, funct3=0x2).
uint32_t SLT(uint32_t rd, uint32_t rs1, uint32_t rs2) {
    return r_type(isa::FUNCT7_BASE, rs2, rs1, isa::FUNCT3_SLT, rd, isa::OP_ALU_R);
}

// ---- a recording full-pipeline run -----------------------------------------
struct WbRec {
    uint32_t warp_id = 0;
    uint32_t dest_reg = 0;
    ExecUnit source_unit = ExecUnit::NONE;
    uint64_t issue_cycle = 0;   // stamped at unit-accept
    uint64_t commit_cycle = 0;  // arbiter commit cycle
};

struct PipeRun {
    SimConfig config;
    FunctionalModel model;
    Stats stats;
    std::vector<WbRec> wbs;
    uint64_t total_cycles = 0;  // TimingModel::cycle_count() at run completion (Group F4)

    explicit PipeRun(uint32_t num_warps) : config(), model(config) {
        config.num_warps = num_warps;
        config.start_pc = 0;
        config.instruction_buffer_depth = 3;          // spec default
        config.external_memory_latency_cycles = 17;   // spec default
        // The reference traces are hand-derived at the 32-bank scratchpad
        // geometry (timing_reference_traces.md states this explicitly); pin
        // it so the traces stay valid independent of the architectural
        // default.
        config.shared_mem_banks = 32;
        // multiply_pipeline_stages default 3; DIVIDE/TLOOKUP latencies compile-time.
    }

    void run(const std::vector<uint32_t>& prog, uint64_t max_cycles = 20000) {
        model = FunctionalModel(config);  // rebuild with final config (args etc.)
        for (size_t i = 0; i < prog.size(); ++i)
            model.instruction_memory().write(static_cast<uint32_t>(i), prog[i]);
        model.init_kernel(config);

        TimingModel timing(config, model, stats);
        std::optional<std::pair<uint32_t, uint64_t>> last_key;  // (warp, issue_cycle)
        for (uint64_t i = 0; i < max_cycles; ++i) {
            const bool keep = timing.tick();
            total_cycles = timing.cycle_count();
            const auto& wb = timing.current_committed_writeback();
            if (wb.has_value()) {
                std::pair<uint32_t, uint64_t> key{wb->warp_id, wb->issue_cycle};
                if (!last_key.has_value() || *last_key != key) {
                    wbs.push_back(WbRec{wb->warp_id, wb->dest_reg, wb->source_unit,
                                        wb->issue_cycle, timing.cycle_count()});
                    last_key = key;
                }
            }
            if (!keep) break;
        }
    }

    const WbRec* first(uint32_t warp, uint32_t dest) const {
        for (const auto& r : wbs)
            if (r.warp_id == warp && r.dest_reg == dest) return &r;
        return nullptr;
    }
    std::vector<const WbRec*> all(uint32_t warp, uint32_t dest) const {
        std::vector<const WbRec*> out;
        for (const auto& r : wbs)
            if (r.warp_id == warp && r.dest_reg == dest) out.push_back(&r);
        return out;
    }
    uint32_t reg(uint32_t w, uint32_t l, uint32_t r) const { return model.register_file().read(w, l, r); }
};

// ---- Group E support: TENSOR is off-arbiter, so its completions never show
// up in PipeRun's WritebackEntry stream. Absolute completion cycles are
// tracked via stats.tensor_mma_count deltas instead -- the same technique
// test_tensor_orchestrator.cpp's file header documents as the only
// completion-timing observability route through the full TimingModel (no
// public accessor for the Scoreboard's outstanding-tensor counter or the
// TensorUnit's FIFO exists at this level). Returns the absolute cycle
// (TimingModel::cycle_count()) at which the (n+1)-th TMMA completion fires,
// or nullopt if fewer than n+1 completions occur within max_cycles.
std::optional<uint64_t> tmma_completion_cycle(const std::vector<uint32_t>& prog,
                                              uint32_t num_warps, uint32_t n,
                                              uint64_t max_cycles = 5000) {
    SimConfig config;
    config.num_warps = num_warps;
    config.start_pc = 0;
    config.instruction_buffer_depth = 3;
    // The Group E reference traces are hand-derived at the 32-bank geometry
    // (timing_reference_traces.md states the derivation geometry explicitly);
    // pin it so the traces stay valid independent of the architectural
    // default.
    config.shared_mem_banks = 32;
    FunctionalModel model(config);
    for (size_t i = 0; i < prog.size(); ++i)
        model.instruction_memory().write(static_cast<uint32_t>(i), prog[i]);
    model.init_kernel(config);
    Stats stats;
    TimingModel timing(config, model, stats);
    uint64_t prev = 0;
    uint32_t seen = 0;
    for (uint64_t i = 0; i < max_cycles; ++i) {
        const bool keep = timing.tick();
        if (stats.tensor_mma_count > prev) {
            if (seen == n) return timing.cycle_count();
            ++seen;
            prev = stats.tensor_mma_count;
        }
        if (!keep) break;
    }
    return std::nullopt;
}

// ---- Group F support: direct FunctionalModel driving (mirrors
// test_divergence_functional.cpp's run_warp/next_pc/load_program helpers,
// duplicated here since those are file-local to a different TU). Used for
// the F3 stack/pop-order check, which is an architectural (functional-model)
// claim -- spec sec 2.6 -- not something the timing-model's WbRec stream can
// observe directly (JOIN/SETRPC/branches never write a GPRF register).
// JOIN_SWITCH redirects via div_next_pc; every other outcome (UNIFORM_BRANCH
// taken, DIVERGE_PUSH falling through with branch_taken=false, JOIN_MERGE/
// JOIN_NOP, SETRPC, JAL/JALR) is covered by the generic is_branch/
// branch_taken check or the plain pc+4 fallthrough.
uint32_t f_next_pc(const TraceEvent& evt, uint32_t pc) {
    if (evt.div_outcome == DivergenceOutcome::JOIN_SWITCH) {
        return evt.div_next_pc;
    } else if (evt.is_branch && evt.branch_taken) {
        return evt.branch_target;
    } else {
        return pc + 4;
    }
}
std::vector<TraceEvent> f_run_warp(FunctionalModel& model, uint32_t start_pc,
                                    WarpId warp = 0, uint32_t max_steps = 300) {
    std::vector<TraceEvent> events;
    uint32_t pc = start_pc;
    for (uint32_t step = 0; step < max_steps; ++step) {
        if (!model.is_warp_active(warp)) break;
        if (model.is_panicked()) break;
        TraceEvent evt = model.execute(warp, pc);
        events.push_back(evt);
        if (model.is_panicked()) break;
        if (evt.is_ecall || evt.is_ebreak) break;
        pc = f_next_pc(evt, pc);
    }
    return events;
}
void f_load_program(FunctionalModel& model, const std::vector<uint32_t>& words) {
    for (uint32_t i = 0; i < words.size(); ++i)
        model.instruction_memory().write(i, words[i]);
}
// Lanes [lo, hi] inclusive as a bitmask (mirrors test_divergence_functional.cpp).
uint32_t f_lane_mask(uint32_t lo, uint32_t hi) {
    uint32_t mask = 0;
    for (uint32_t l = lo; l <= hi; ++l) mask |= (1u << l);
    return mask;
}
constexpr uint32_t F_FULL_MASK = 0xFFFFFFFFu;

// ---- Group F support: the F1/F2/negative-control if/else skeleton (spec
// sec 2.6, doc Group F scenarios F1/F2). Word-index layout:
//   0: CSRRS x1,lane_id   4: SETRPC join   8: BLT x1,x2,else
//   c: ifA (x10=111)     10: ifB (x11=222) 14: JAL join (over else)
//  18: else (x12=333)    1c: JOIN          20: next (x13=444)   24: ECALL
// x1 = lane_id is a GENUINE per-lane source; kernel_args (config.kernel_args)
// only preload lane-UNIFORM values (register_file.h's init_warp broadcasts
// the same 6 scalars to every lane), so no per-lane condition can come from
// kernel_args alone -- an explicit CSRRS is structurally unavoidable for a
// real divergent branch. x2 = threshold comes from kernel_args[1] (free, no
// extra instruction, uniform is fine since it's just the split point).
// threshold=16 reproduces F1's split exactly (T = lanes 0-15 take the
// "else" body, Mif = lanes 16-31 fall through to the "if" body). threshold=0
// makes BLT (lane_id < 0) uniformly false for every lane -- always
// not-taken, used by the negative control (same divergence-CAPABLE binary,
// uniform runtime condition).
//
// Because of the mandatory leading CSRRS, this skeleton's absolute cycles are
// NOT simply the doc's F1 numbers plus one back-to-back issue slot: BLT
// genuinely READS x1 (rs1), which CSRRS just wrote, so it is a true RAW
// consumer (spec sec 4.7/8, doc A1: with a 4-stage ALU producer the write
// commits at producer_E+8 and its scoreboard clear is visible to the ELIG
// scan at producer_E+10, so a dependent cannot be judged eligible before
// that), not merely "one extra independent op ahead of SETRPC". SETRPC sits
// between them but does not read x1, so it covers only 1 of the 10 required
// cycles -- BLT is held to CSRRS_E+10, not CSRRS_E+2. SETRPC is judged at
// ELIG 5 (doc: 4, +1, unaffected -- it doesn't read x1), but BLT (T_br) is
// judged at ELIG 14 (doc: 5, +9, RAW-bound, not +1). Every DP2/DP3/DP4
// relative offset (+12 flush refill, +7 correct-resolve bubble, +1
// back-to-back) composes exactly as pinned from that corrected T_br=14
// anchor -- validated against F2's literal doc-exact numbers below, where x1
// comes from kernel_args (pre-existing state, never "issued", so BLT there
// has no RAW wait at all and matches the doc's T_br=5 verbatim).
std::vector<uint32_t> build_f1_shape() {
    return {
        CSRRS(1, isa::CSR_LANE_ID),      // 0x00
        SETRPC(0x1c - 0x04),             // 0x04 arm rpc = join (0x1c)
        BLT(1, 2, 0x18 - 0x08),          // 0x08 branch -> else (0x18)
        ADDI(10, 0, 111),                // 0x0c if A
        ADDI(11, 0, 222),                // 0x10 if B
        JAL(0, 0x1c - 0x14),             // 0x14 j join (skip else)
        ADDI(12, 0, 333),                // 0x18 else C
        JOIN(),                          // 0x1c join
        ADDI(13, 0, 444),                // 0x20 next (reconverged)
        ECALL(),                         // 0x24
    };
}

// Divergent-load skeleton: a genuinely divergent LOAD. x1 = lane_id;
// x5 = lane_id*4 + 1024 (address, via MUL then ADDI); x2 = threshold
// (kernel_args[1]); x4 = 4 (MUL multiplier, kernel_args[3]). Lanes >=
// threshold fall through to the LW (the divergent memory op); lanes <
// threshold take the else body (an unrelated register write, so there is no
// WAW ambiguity on x10 -- only the LW ever writes it). The reconverged tail
// reads x10, which can only issue once the scoreboard's pending bit on x10
// clears -- i.e. once the LW's gather buffer actually retires its writeback.
// The +1024 offset is deliberate: it pushes the active lanes' real addresses
// onto line 8 (1024/128), strictly away from line 0 -- the line a freshly
// default-constructed TraceEvent's mem_addresses[lane]==0 (an inactive
// lane's untouched/"stale" slot) would fall on. This makes the
// total_line_requests==1 check below genuinely discriminate a masked
// residual seed (spec §5.2) from an unmasked one: an unmasked seed would
// pull in the 16 (distinct-from-real) stale zero-addresses and require a
// SECOND line request for line 0, not merge invisibly into line 8. Word-
// index layout:
//   0: CSRRS x1,lane_id   4: MUL x5,x1,x4      8: ADDI x5,x5,1024
//   c: SETRPC join       10: BLT x1,x2,else   14: LW x10,0(x5)
//  18: JAL join (skip else)  1c: else (x11=999)  20: JOIN
//  24: ADD x13,x10,x0    28: ECALL
std::vector<uint32_t> build_divergent_load_shape() {
    return {
        CSRRS(1, isa::CSR_LANE_ID),      // 0x00
        MUL(5, 1, 4),                    // 0x04  x5 = lane_id * x4(=4)
        ADDI(5, 5, 1024),                // 0x08  x5 += 1024 (push off line 0)
        SETRPC(0x20 - 0x0c),             // 0x0c  arm rpc = join (0x20)
        BLT(1, 2, 0x1c - 0x10),          // 0x10  lane_id < threshold -> else
        LW(10, 5, 0),                    // 0x14  if-body: divergent load, addr=lane_id*4+1024
        JAL(0, 0x20 - 0x18),             // 0x18  skip else -> join
        ADDI(11, 0, 999),                // 0x1c  else-body (unrelated dest)
        JOIN(),                          // 0x20  join
        ADD(13, 10, 0),                  // 0x24  reconverged: RAW on x10
        ECALL(),                         // 0x28
    };
}

// F2's minimal skeleton (doc "Same binary as F1, but bne is uniform
// not-taken"): NO CSRRS needed -- the doc's own abstraction assumes x1/x2
// are already in registers, and since F2's condition is uniform by
// construction, kernel_args (lane-uniform) suffice directly with zero setup
// instructions. This hits the doc's literal absolute cycles (SETRPC issues
// at scheduler-cycle 4, matching the file's established P1 calibration).
// x1 = kernel_args[0] (any value >= threshold), x2 = kernel_args[1]
// (threshold) -- BLT(x1,x2) is uniformly false (not-taken) for every lane.
std::vector<uint32_t> build_f2_instrumented() {
    return {
        SETRPC(0x18 - 0x00),             // 0x00 arm rpc = join (0x18)
        BLT(1, 2, 0x14 - 0x04),          // 0x04 branch -> else (0x14), uniform not-taken
        ADDI(10, 0, 111),                // 0x08 if A
        ADDI(11, 0, 222),                // 0x0c if B
        JAL(0, 0x18 - 0x10),             // 0x10 j join (skip else)
        ADDI(12, 0, 333),                // 0x14 else C (dead)
        JOIN(),                          // 0x18 join (empty stack -> no-op)
        ADDI(13, 0, 444),                // 0x1c next (reconverged)
        ECALL(),                         // 0x20
    };
}

// Bare comparison (doc "identical code with the SETRPC/JOIN removed"): the
// same if/else shape with no reconvergence bookkeeping at all.
std::vector<uint32_t> build_f2_bare() {
    return {
        BLT(1, 2, 0x10 - 0x00),          // 0x00 branch -> else (0x10), uniform not-taken
        ADDI(10, 0, 111),                // 0x04 if A
        ADDI(11, 0, 222),                // 0x08 if B
        JAL(0, 0x14 - 0x0c),             // 0x0c j next (skip else)
        ADDI(12, 0, 333),                // 0x10 else C (dead)
        ADDI(13, 0, 444),                // 0x14 next
        ECALL(),                         // 0x18
    };
}

}  // namespace

// =================== Calibration: P1 and independent spacing =================
TEST_CASE("RefTrace calibration: first-issue cycle and independent spacing", "[reftrace][calib]") {
    PipeRun r(1);
    r.run({ADDI(5, 0, 7), ADDI(6, 0, 8), ADDI(7, 0, 9), ECALL()});

    const WbRec* a = r.first(0, 5);
    const WbRec* b = r.first(0, 6);
    const WbRec* c = r.first(0, 7);
    REQUIRE(a);
    REQUIRE(b);
    REQUIRE(c);

    // P1: I0's ELIG = issue_cycle - 4 (the four issue-path edges, file header
    // note). Reference predicts ELIG == 4 (fetch @1, fetch register @2,
    // decode rank @3, buffer and evaluation @4; pick @5, ACT @6, face @7),
    // i.e. stamped issue_cycle == 8.
    CAPTURE(a->issue_cycle, a->commit_cycle);
    CHECK(a->issue_cycle == 8);  // flagged ambiguity #1 — reports actual if it differs

    // Back-to-back independent ALU ops are judged one cycle apart.
    CHECK(b->issue_cycle - a->issue_cycle == 1);
    CHECK(c->issue_cycle - b->issue_cycle == 1);

    // P2 spot: ALU ELIG->writeback offset = (commit-issue) + 4 == 8. The
    // stamp is the unit-accept cycle (ELIG + 4), so adding the 4 recovers the
    // ELIG-relative offset: the four registered issue-path edges plus the
    // ALU's own 4 pipeline stages (EX0/EX1/EX2/EX3, spec sec 4.6).
    CHECK((a->commit_cycle - a->issue_cycle) + 4 == 8);
}

TEST_CASE("RefTrace calibration: a lone streaming warp issues 3 of every 5 cycles",
          "[reftrace][calib]") {
    // P1's steady-state cadence. Spec sec 4.2's depth-3 capacity gate counts
    // the buffer's COMMITTED occupancy plus the two in-flight slots (fetch
    // register, decode rank), and the pop lands at the SELECT edge -- one
    // cycle after the ELIG that judged the head -- so the judged head is still
    // counted on its pick cycle and the gate closes for two cycles per period:
    // fetches at 1,2,3 / 6,7,8 / 11,... -> ELIG at 4,5,6 / 9,10,11 / 14 ->
    // stamps 8,9,10 / 13,14,15 / 18. A gate that read a same-cycle pop credit
    // would close for one cycle and give 3 of 4 instead.
    PipeRun r(1);
    r.run({ADDI(5, 0, 1), ADDI(6, 0, 2), ADDI(7, 0, 3), ADDI(8, 0, 4),
           ADDI(9, 0, 5), ADDI(10, 0, 6), ADDI(11, 0, 7), ECALL()});
    const uint64_t expected[7] = {8, 9, 10, 13, 14, 15, 18};
    for (uint32_t i = 0; i < 7; ++i) {
        const WbRec* w = r.first(0, 5 + i);
        REQUIRE(w);
        CAPTURE(i, w->issue_cycle);
        CHECK(w->issue_cycle == expected[i]);
    }
}

// =============================== Group A =====================================
TEST_CASE("RefTrace A1: RAW ALU->ALU stalls dependent by 10 issue cycles", "[reftrace][scoreboard]") {
    PipeRun r(1);
    r.run({ADD(5, 1, 2), ADD(6, 5, 3), ECALL()});
    const WbRec* p = r.first(0, 5);
    const WbRec* d = r.first(0, 6);
    REQUIRE(p);
    REQUIRE(d);
    CAPTURE(p->issue_cycle, d->issue_cycle);
    // E_d - E_p = 6 + ExecLat(ALU=4): the four issue-path edges to the
    // producer's accept, its four stages, the arbiter's registered committed
    // pulse and the scoreboard's own latch (the clear is visible to the ELIG
    // scan two cycles after the consume, spec sec 4.7/8; doc P3).
    CHECK(d->issue_cycle - p->issue_cycle == 10);
}

TEST_CASE("RefTrace A2: RAW MUL->ALU stalls dependent by 17 issue cycles", "[reftrace][scoreboard]") {
    PipeRun r(1);
    r.run({MUL(5, 1, 2), ADD(6, 5, 3), ECALL()});
    const WbRec* p = r.first(0, 5);
    const WbRec* d = r.first(0, 6);
    REQUIRE(p);
    REQUIRE(d);
    CAPTURE(p->issue_cycle, d->issue_cycle);
    // 6 + ExecLat(MUL) where ExecLat = STAGES(4) + the 4-lane drain tail
    // (ceil(32/4) - 1 = 7) = 11 (reference doc P2/A2).
    CHECK(d->issue_cycle - p->issue_cycle == 17);
}

TEST_CASE("RefTrace A3: RAW DIV->ALU stalls dependent by 281 issue cycles", "[reftrace][scoreboard]") {
    PipeRun r(1);
    // DECOUPLED-WRITEBACK NARROW DIVIDE (spec §4.6/§4.7). Make the worst case
    // EXPLICIT: signed DIV of INT_MIN / 1 -> 32 iterations in every one of
    // the 8 lane-groups (all lanes share the dividend), so
    // K = 8 * (32 + 2) = kDivideWorstCompute = 272. The divide is accepted at
    // E+4; compute occupies the face and SELECT cycles plus the K
    // group-schedule cycles, and the finished rank then traverses the PUSH
    // completion stage, so the slot load is committed at E+278. For the
    // WORST-CASE divide there is no opportunistic window — the result is DUE
    // at its reserved slot E+279 the moment it appears, so it drains at
    // E+279 exactly. The clear is visible to the ELIG scan two cycles after
    // the consume (doc P3), so the dependent is judged @E+281:
    // spacing = kDivideWorstCompute + 9 = 281.
    r.config.kernel_args[0] = 0x80000000u;  // x1 = INT_MIN
    r.config.kernel_args[1] = 1;            // x2 = 1
    r.run({DIV(5, 1, 2), ADD(6, 5, 3), ECALL()});
    const WbRec* p = r.first(0, 5);
    const WbRec* d = r.first(0, 6);
    REQUIRE(p);
    REQUIRE(d);
    CAPTURE(p->issue_cycle, d->issue_cycle);
    CHECK(d->issue_cycle - p->issue_cycle == kDivideWorstCompute + 9);
}

TEST_CASE("RefTrace A4: WAW asymmetric latency holds second writer + no reorder", "[reftrace][scoreboard]") {
    PipeRun r(1);
    r.config.kernel_args[0] = 10;  // x1
    r.config.kernel_args[1] = 2;   // x2  -> DIV x5 = 5
    r.config.kernel_args[2] = 7;   // x3
    r.config.kernel_args[3] = 3;   // x4  -> ADD x5 = 10
    r.run({DIV(5, 1, 2), ADD(5, 3, 4), ECALL()});
    auto x5 = r.all(0, 5);
    REQUIRE(x5.size() == 2);
    const WbRec* divw = x5[0];
    const WbRec* addw = x5[1];
    CHECK(divw->source_unit == ExecUnit::DIVIDE);
    CHECK(addw->source_unit == ExecUnit::ALU);
    CAPTURE(divw->issue_cycle, addw->issue_cycle);
    // DECOUPLED-WRITEBACK NARROW DIVIDE (spec §4.6/§4.7). DIV x5 = 10/2:
    // signed DIV uses the dividend magnitude. |10| = 0b1010 -> msb 3; 4
    // iterations per lane-group (divisor ignored), so K = 8 * (4 + 2) = 48.
    // The divide is accepted at E+4; the face and SELECT cycles, the group
    // schedule, and the PUSH completion stage commit the slot load at E+54
    // and, with a SINGLE warp and an otherwise-idle writeback port (the
    // dependent ADD is WAW-stalled), the result drains OPPORTUNISTICALLY at
    // E+55 — the earliest the slot is occupied, well before the reserved slot
    // E+279. This preserves the early-exit latency; the clear reaches the
    // ELIG scan two cycles later (doc P3), so the WAW dependent-issue spacing
    // is K + 9 = 57.
    CHECK(addw->issue_cycle - divw->issue_cycle == 57);    // WAW held to the clear
    CHECK(divw->commit_cycle < addw->commit_cycle);        // program order preserved
    CHECK(r.reg(0, 0, 5) == 10);                           // final value = ADD (last writer)
}

TEST_CASE("RefTrace A5: WAR is not tracked (no stall) + I0 read old value", "[reftrace][scoreboard]") {
    PipeRun r(1);
    r.config.kernel_args[0] = 10;  // x1
    r.config.kernel_args[1] = 20;  // x2 -> ADD x5 = 30
    r.config.kernel_args[2] = 5;   // x3
    r.config.kernel_args[3] = 6;   // x4 -> ADD x1 = 11
    r.run({ADD(5, 1, 2), ADD(1, 3, 4), ECALL()});
    const WbRec* p = r.first(0, 5);
    const WbRec* q = r.first(0, 1);
    REQUIRE(p);
    REQUIRE(q);
    CAPTURE(p->issue_cycle, q->issue_cycle);
    CHECK(q->issue_cycle - p->issue_cycle == 1);  // WAR not a hazard
    CHECK(r.reg(0, 0, 5) == 30);                  // I0 saw the pre-overwrite x1
    CHECK(r.reg(0, 0, 1) == 11);
}

TEST_CASE("RefTrace A6: independent ops issue back-to-back (no false stall)", "[reftrace][scoreboard]") {
    PipeRun r(1);
    r.run({ADD(5, 1, 2), ADD(6, 3, 4), ADD(7, 1, 3), ECALL()});
    const WbRec* a = r.first(0, 5);
    const WbRec* b = r.first(0, 6);
    const WbRec* c = r.first(0, 7);
    REQUIRE(a);
    REQUIRE(b);
    REQUIRE(c);
    CHECK(b->issue_cycle - a->issue_cycle == 1);
    CHECK(c->issue_cycle - b->issue_cycle == 1);
}

TEST_CASE("RefTrace A8: two warps' divides serialize on the single DIVIDE unit", "[reftrace][scoreboard]") {
    PipeRun r(2);
    // DECOUPLED-WRITEBACK NARROW DIVIDE (spec §4.6, §4.3). The serialization
    // lower bound is a function of the FIRST divide's occupancy, so pin it to
    // the worst case. INT_MIN / 1 -> 32 iterations in every lane-group
    // (signed DIV uses the dividend magnitude; |INT_MIN| msb 31 -> 32;
    // divisor ignored) -> K = kDivideWorstCompute = 272. The second warp's
    // divide is structurally blocked on the single DivideUnit
    // (current_busy() is FULL occupancy — compute, the PUSH stage, and the
    // buffered result, spec §4.6; the ELIG->accept travel window
    // kDivideTravelWindow covers the evaluations before busy_ is readable)
    // until the first's result DRAINS through the writeback port, so
    // warp-switching does NOT overlap them at all. For these operands the
    // drain is the reserved slot E+279, the busy wire reads clear at E+280
    // and that evaluation admits the second divide: stamps K + 8 apart (doc
    // A8); the bound asserted here is the operand-independent floor.
    r.config.kernel_args[0] = 0x80000000u;  // x1 = INT_MIN
    r.config.kernel_args[1] = 1;            // x2 = 1
    r.run({DIV(5, 1, 2), ECALL()});
    const WbRec* d0 = r.first(0, 5);
    const WbRec* d1 = r.first(1, 5);
    REQUIRE(d0);
    REQUIRE(d1);
    CAPTURE(d0->issue_cycle, d1->issue_cycle);
    CHECK(r.stats.div_stats.instructions == 2);
    CHECK(d1->issue_cycle - d0->issue_cycle >= kDivideWorstCompute);
}

// =============================== Group B =====================================
TEST_CASE("RefTrace B-correct: forward not-taken branch, no flush", "[reftrace][branch]") {
    PipeRun r(1);
    r.run({ADDI(5, 0, 1), BNE(0, 0, 8), ADDI(6, 0, 42), ECALL()});
    CHECK(r.stats.branch_flushes == 0);
    CHECK(r.stats.branch_predictions == 1);
    CHECK(r.stats.branch_mispredictions == 0);
    CHECK(r.reg(0, 0, 6) == 42);  // fall-through executed
}

TEST_CASE("RefTrace B2: forward taken mispredict flushes; redirect timing", "[reftrace][branch]") {
    PipeRun r(1);
    // 0:ADDI x20  1:BEQ x0,x0,+8 (taken->idx3)  2:ADDI x21(wrong)  3:ADDI x22(target) 4:ECALL
    r.run({ADDI(20, 0, 1), BEQ(0, 0, 8), ADDI(21, 0, 99), ADDI(22, 0, 42), ECALL()});
    const WbRec* pre = r.first(0, 20);
    const WbRec* tgt = r.first(0, 22);
    REQUIRE(pre);
    REQUIRE(tgt);
    CHECK(r.first(0, 21) == nullptr);  // wrong-path instruction never retires
    CHECK(r.stats.branch_flushes == 1);
    CHECK(r.stats.branch_mispredictions == 1);
    CHECK(r.stats.branch_predictions == 1);
    CHECK(r.reg(0, 0, 22) == 42);
    CHECK(r.reg(0, 0, 21) == 0);
    // P4: the branch resolves in the ALU's final stage (EX3), seven cycles
    // after its ELIG (the four issue-path edges to EX0, then EX1/EX2/EX3),
    // and the front end registers the redirect once before applying it, so
    // a mispredict's first correct-path ELIG is T+12 (resolve T+7 ->
    // registered apply/flush T+8 -> redirected fetch T+9 -> fetch register
    // T+10 -> decode rank T+11 -> buffer and evaluation T+12). `pre` is
    // judged at T-1, so (tgt.issue - pre.issue) == 13.
    CAPTURE(pre->issue_cycle, tgt->issue_cycle);
    CHECK(tgt->issue_cycle - pre->issue_cycle == 13);
}

TEST_CASE("RefTrace B3: JAL predicted-taken and correct; target issues 7 after the JAL",
          "[reftrace][branch]") {
    PipeRun r(1);
    // 0:JAL x1,+8 (-> idx 2)  1:ADDI x21 (skipped)  2:ADDI x23 (target)  3:ECALL
    r.run({JAL(1, 8), ADDI(21, 0, 21), ADDI(23, 0, 23), ECALL()});
    const WbRec* jal = r.first(0, 1);   // JAL writes the return address to x1
    const WbRec* tgt = r.first(0, 23);
    REQUIRE(jal);
    REQUIRE(tgt);
    CHECK(r.first(0, 21) == nullptr);   // the skipped word never retires
    CHECK(r.stats.branch_flushes == 0);
    CHECK(r.stats.branch_mispredictions == 0);
    CHECK(r.reg(0, 0, 1) == 4);         // PC+4 of the JAL at PC 0
    CHECK(r.reg(0, 0, 23) == 23);
    // P4 correct prediction: the JAL's ELIG T -> EX3 resolve T+7 clears the
    // shadow -> the SELECT at T+8 sees it clear and picks the target, whose
    // verdict the ELIG rank registered at T+7 (the shadow is a SELECT-rank
    // live term, not an evaluation gate). The target's E is therefore T+7:
    // stamps 7 apart (doc B3), one less than a re-evaluation would cost.
    CAPTURE(jal->issue_cycle, tgt->issue_cycle);
    CHECK(tgt->issue_cycle - jal->issue_cycle == 7);
}

TEST_CASE("RefTrace B-loop: backward-taken predicted; single exit mispredict", "[reftrace][branch]") {
    PipeRun r(1);
    r.run({ADDI(6, 0, 5), ADDI(5, 5, 1), BNE(5, 6, -4), ECALL()});
    CHECK(r.stats.branch_predictions == 5);
    CHECK(r.stats.branch_mispredictions == 1);
    CHECK(r.stats.branch_flushes == 1);
    CHECK(r.reg(0, 0, 5) == 5);
}

TEST_CASE("RefTrace B4: JALR always mispredicts; redirect timing", "[reftrace][branch]") {
    PipeRun r(1);
    r.config.kernel_args[0] = 16;  // x1 = target byte addr = instruction index 4
    // 0:JALR x2,x1,0  1:ADDI x21 2:ADDI x22 3:ADDI x24  4:ADDI x23(target) 5:ECALL
    r.run({JALR(2, 1, 0), ADDI(21, 0, 21), ADDI(22, 0, 22), ADDI(24, 0, 24),
           ADDI(23, 0, 23), ECALL()});
    const WbRec* jalr = r.first(0, 2);  // JALR writes return address to x2
    const WbRec* tgt = r.first(0, 23);
    REQUIRE(jalr);
    REQUIRE(tgt);
    CHECK(r.first(0, 21) == nullptr);
    CHECK(r.first(0, 22) == nullptr);
    CHECK(r.first(0, 24) == nullptr);
    CHECK(r.stats.branch_flushes == 1);
    CHECK(r.stats.branch_mispredictions == 1);
    CHECK(r.stats.branch_predictions == 1);
    CHECK(r.reg(0, 0, 23) == 23);
    CHECK(r.reg(0, 0, 2) == 4);  // PC+4 of JALR at PC 0
    // P4: JALR ELIG T -> EX3 resolve T+7 -> registered apply T+8 -> target
    // ELIG T+12 => diff 12.
    CAPTURE(jalr->issue_cycle, tgt->issue_cycle);
    CHECK(tgt->issue_cycle - jalr->issue_cycle == 12);
}

// =============================== Group D =====================================
TEST_CASE("RefTrace D1: load-use; dependent stalls until gather writeback", "[reftrace][memory]") {
    PipeRun r(1);
    r.config.kernel_args[0] = 0;  // x1 = base addr 0 (all 32 lanes same line -> coalesced)
    r.run({LW(5, 1, 0), ADD(6, 5, 3), ECALL()});
    const WbRec* l = r.first(0, 5);
    const WbRec* d = r.first(0, 6);
    REQUIRE(l);
    REQUIRE(d);
    const uint64_t load_latency = l->commit_cycle - l->issue_cycle;
    CAPTURE(load_latency, l->issue_cycle, l->commit_cycle, d->issue_cycle);
    CHECK(load_latency >= 17);                    // variable, >= external memory latency
    CHECK(d->issue_cycle > l->commit_cycle);      // dependent issues after load commits (clear-via-gather)
    // Doc D1, the cold-line form at the banked pin: the load's ELIG 4 ->
    // LD/ST accept (the stamp) 8 -> cache accepts A+13 = 21 -> the P5.3 fill
    // chain -> request stands and the arbiter commits @67 (accept + 59) ->
    // clear visible to the ELIG scan @69 (commit + 2, doc P3) -> the
    // dependent is judged @69 and accepted (stamped) @73.
    CHECK(l->issue_cycle == 8);
    CHECK(l->commit_cycle == 67);
    CHECK(d->issue_cycle == 73);
    CHECK(d->issue_cycle == l->commit_cycle + 6);
    CHECK(r.stats.load_misses >= 1);              // first-touch miss
    CHECK(r.stats.load_hits == 0);
    CHECK(r.stats.unique_lines_histogram[0] >= 1);  // fully-coalesced load
    CHECK(r.stats.external_memory_reads >= 1);
    // D1's hand-derived cycle numbers assume a collision-free run: the lone
    // warp's dependent ADD cannot be due on the cycle its own load retires,
    // so the arbiter never preempts and the domain never freezes. Any change
    // that introduced a collision here would shift every cycle in the trace
    // by one frozen cycle (§4.7's registered stall) while every check above
    // still passed, so the absence is asserted rather than assumed.
    CHECK(r.stats.fixed_writeback_preempted_cycles == 0);
    CHECK(r.stats.writeback_frozen_cycles == 0);
}

TEST_CASE("RefTrace C-same-line: the 2nd same-line load chains; one external read",
          "[reftrace][memory]") {
    PipeRun r(1);
    r.config.kernel_args[0] = 0;
    // Two loads to the same line from one warp. The warp's gather-entry set
    // (§5.2.1, gather_entries = 4) lets the second issue while the first's
    // fill is still in flight, so it does NOT wait for the line to install:
    // it misses, finds the in-flight fill, and chains as a SECONDARY that
    // inherits the primary's fetch (§5.4). One external read serves both.
    r.run({LW(5, 1, 0), LW(7, 1, 0), ECALL()});
    CAPTURE(r.stats.load_hits, r.stats.load_misses, r.stats.external_memory_reads);
    CHECK(r.stats.load_misses == 2);
    CHECK(r.stats.load_hits == 0);
    CHECK(r.stats.mshr_merged_loads == 1);
    CHECK(r.stats.external_memory_reads == 1);
    // Two fully-coalesced loads (each one line) → two single-line accesses and
    // two total line requests.
    CHECK(r.stats.unique_lines_histogram[0] == 2);
    CHECK(r.stats.total_line_requests == 2);
}

// =============================== Group E =====================================
// Tensor orchestrator (spec sec 4.6.1/2.2/2.5/8). The other four dedicated
// tensor test files (test_tensor_orchestrator.cpp, test_twait_interlock.cpp,
// test_smem_stream_arbitration.cpp, test_tensor_backpressure.cpp) already
// cover the RELATIVE claims from the reference doc's Group E (steady-state
// 16-cycle back-to-back spacing; the TMEMZ-after-TMMA completion+2 identity;
// SMEM ownership releasing at stream end, not completion) via issue-cycle
// deltas that are immune to any frontend-depth offset. The three cases below
// are the reference-trace-style ABSOLUTE-cycle claims that aren't exercised
// elsewhere -- tied to P1's ELIG anchor (the first evaluation at 4, the unit
// accept at 8), matching this file's Group A/B/D convention.

TEST_CASE("RefTrace E1 (Group E sec 'single TMMA from idle'): TMMA completion "
          "absolute cycle from a clean single-warp launch",
          "[reftrace][tensor]") {
    // E=4 (P1, clean single-warp launch) -> unit-input/accept A=E+4=8 (P2's
    // generic ELIG->unit-input offset applies to TENSOR identically to
    // every other unit -- TMMA completes operand collection in 1 cycle,
    // sec 4.4) -> SMEM ownership grant condition (SharedMemoryUnit
    // committed-busy false AND an op needs SMEM) true @A (SharedMemoryUnit
    // idle from launch) -> grant COMMITTED @A+1=9 (sec 5.7: REGISTERED grant,
    // staged @8, readable @9) -> the operand staging buffer's fill is DECIDED
    // @10 (sec 4.6.1's decide/act split: the decision claims the slot and
    // latches the fill descriptor, driving no scratchpad address) -> its 4
    // bank-row reads run on cycles 11..14 (a 256-B tile is two 128-B aligned
    // bank-row reads, and A and B are fetched on SEPARATE cycles; this is a
    // COLD start so the A tile is not resident and both operands are fetched)
    // -> operands resident, weight-stream start S = 15
    // (sec 4.6.1's start gate: the stream begins only once both operands are
    // fully resident) -> completion = S + array_dim +
    // (array_input_stage_depth + 2*array_dim + mac_pipeline_depth)
    // + tmem_rmw_pipeline_depth = S+55 = 70 (= A + 62: the whole chain past
    // the accept is independent of the issue stage's depth)
    // (sec 4.6.1's pinned formula, array_dim=16; completion fires the cycle
    // the op's FINAL TMEM WRITE IS PRESENTED, and TMMA's `+=` writeback is a
    // 3-stage read-modify-write against the row-parity TMEM slices behind the
    // array). FLAGGED (see the
    // reference doc's Ambiguities): the exact accept->grant->fill-decide
    // hop count (two registered hops vs. one) is the one link in this
    // chain not pinned to the cycle by spec text alone.
    auto c = tmma_completion_cycle({TMMA_LO(0, 0, 5), TWAIT(), ECALL()}, 1, 0);
    REQUIRE(c.has_value());
    CAPTURE(*c);
    CHECK(*c == 70);
}

TEST_CASE("RefTrace E2 (Group E sec 'TMEMRD: ungated, ordinary ALU offset-8'): "
          "TMEMRD issues in program order at a nonzero outstanding count, and "
          "TWAIT is what orders it",
          "[reftrace][tensor]") {
    // Doc E4(a) -- NO GATE. The outstanding-tensor counter gates TWAIT and
    // nothing else (sec 4.3/8), so a TMEMRD following a TMMA issues on the
    // very next evaluation cycle rather than waiting for the completion. Row
    // 40 is disjoint from the 16 rows TMMA row 5 sweeps (5..20), so the read
    // is contract-legal (sec 7.1) -- which is exactly why it is observable:
    // the same trace on row 5 would be an UNPREDICTABLE read and the hazard
    // checker would abort the run.
    //
    //   TMMA ELIG              = 4  (P1, clean single-warp launch)
    //   TMEMRD ELIG            = 5  (P1 back-to-back independent spacing)
    //   TMEMRD unit-accept/EX0 = 9  (P2, ELIG + 4)
    //   TMEMRD arbiter-consume = 13 (ALU ExecLatency 4: EX0/EX1/EX2/EX3)
    PipeRun ungated(1);
    ungated.run({TMMA_LO(0, 0, 5), TMEMRD(10, 40), ECALL()});
    const WbRec* ug = ungated.first(0, 10);
    REQUIRE(ug);
    CAPTURE(ug->issue_cycle, ug->commit_cycle);
    CHECK(ug->source_unit == ExecUnit::ALU);
    // The stamp is the unit-accept (EX0) cycle and the commit is EX3 + 1, so
    // the stamped span is exactly the ALU's four pipeline stages.
    CHECK(ug->commit_cycle - ug->issue_cycle == 4);
    CHECK(ug->issue_cycle == 9);
    // The read really did happen with the TMMA still in flight (had a gate
    // survived, this would be 0 and issue_cycle would sit ~30 cycles later).
    CHECK(ungated.stats.tmemrd_issued_nonzero_count == 1);
    CHECK(ungated.stats.tmemrd_hazard_violations == 0);
    // The one STRUCTURAL gate a TMEMRD does carry (sec 4.3/7.1's row-parity
    // TMEM read port) is inert here: the port is claimed in the ALU's first
    // stage, EX0 = cycle 9 (the SELECT at 6 queries the drain's parity with
    // lookahead 3 = that cycle), and the TMMA's accumulate-read window is
    // [completion-18, completion-3] = [52, 67]. Nothing was deferred, so the
    // ungated issue cycle above is the unqualified one.
    CHECK(ungated.stats.tmemrd_parity_gate_cycles == 0);

    // Doc E4(b) -- the SOFTWARE drain. The contract-conformant readback is
    // {TMMA; TWAIT; TMEMRD}: TWAIT is judged eligible at completion+1 (E3/E5
    // -- the orchestrator's backward decrement writes the counter's next_
    // state at the completion cycle and the double-buffered scoreboard makes
    // it visible the cycle after) and picked/issue-consumed at completion+2;
    // the ELIG rank running alongside that pick judges the TMEMRD behind it,
    // so its ELIG is completion+2 and its stamped unit-accept completion+6.
    const std::vector<uint32_t> drained = {TMMA_LO(0, 0, 5), TWAIT(),
                                           TMEMRD(10, 5), ECALL()};
    auto completion = tmma_completion_cycle(drained, 1, 0);
    REQUIRE(completion.has_value());

    PipeRun r(1);
    r.run(drained);
    const WbRec* rd = r.first(0, 10);
    REQUIRE(rd);
    CAPTURE(*completion, rd->issue_cycle, rd->commit_cycle);
    CHECK(rd->source_unit == ExecUnit::ALU);
    CHECK(rd->commit_cycle - rd->issue_cycle == 4);  // the EX0/EX1/EX2/EX3 span
    CHECK(rd->issue_cycle == *completion + 2 + 4);
    // Drained before the read: neither checker counter fires, and the read is
    // past the accumulate window entirely, so the parity gate is inert too.
    CHECK(r.stats.tmemrd_issued_nonzero_count == 0);
    CHECK(r.stats.tmemrd_hazard_violations == 0);
    CHECK(r.stats.tmemrd_parity_gate_cycles == 0);
}

TEST_CASE("RefTrace E3 (Group E sec 'TWAIT consumed at issue'): TWAIT releases "
          "the cycle after the completion that clears the counter, then "
          "issue-consumes same cycle",
          "[reftrace][tensor]") {
    auto completion = tmma_completion_cycle(
        {TMMA_LO(0, 0, 5), TWAIT(), ADDI(20, 0, 99), ECALL()}, 1, 0);
    REQUIRE(completion.has_value());

    PipeRun r(1);
    r.run({TMMA_LO(0, 0, 5), TWAIT(), ADDI(20, 0, 99), ECALL()});
    const WbRec* after = r.first(0, 20);
    REQUIRE(after);
    CAPTURE(*completion, after->issue_cycle);

    // TWAIT is issue-consumed (a functional no-op, sec 2.5/4.3): it is judged
    // eligible at completion+1 (registered scoreboard read -- the same
    // completion+1 identity used throughout the dedicated tensor test
    // files' twait_release_cycle helper) and picked at completion+2,
    // advancing the PC with no dispatch output. The next (independent)
    // instruction is judged by the ELIG rank that runs alongside that pick,
    // at completion+2, so its stamped issue_cycle (unit-accept, 2-operand
    // ALU op) is ELIG+4 = completion+6.
    CHECK(after->issue_cycle == *completion + 6);
}

// =============================== Group F =====================================
// Warp divergence: SETRPC/JOIN and divergent branches (spec sec 2.6/4.2,
// resources/timing_reference_traces.md Group F). That doc's own status note:
// clean-room, PRE-implementation traces -- "pinned intended cycle behavior,"
// not yet measured against the simulator (unlike Groups A-E). These tests are
// the first measurement, transcribing scenarios F1-F5.
//
// Shared derivation used throughout (validated against F2's literal doc-exact
// numbers below, which need no extra setup instructions and so measure the
// doc's absolute cycles directly); every cycle is an ELIG cycle E:
//   - correctly-resolved branch/JAL/JOIN (no flush): next_E = this_E + 7
//     (EX3 resolve at +7 clears the shadow; the SELECT at +8 sees it clear
//     and picks the next instruction, whose verdict the ELIG rank registered
//     at +7 -- DP4/DP5/P4-correct; the shadow is a SELECT-rank live term).
//   - flushed branch/JOIN_SWITCH/mispredict: next_E = this_E + 12
//     (full refill -- DP2/DP3/P4-mispredict: EX3 resolve at +7, the front
//     end's registered apply +8, redirected fetch +9, fetch register +10,
//     decode rank +11, buffer and evaluation +12).
//   - back-to-back independent ops: next_E = this_E + 1 (P1/A6).
//   - a RAW consumer of an ALU producer: consumer_E = producer_E + 10 (A1).
// A WritebackEntry's stamped issue_cycle (unit-accept) is E + 4 for the
// 2-operand-class ALU ops used as markers here (file header note).

TEST_CASE("RefTrace F1: divergent forward if/else -- reconvergence, flush/"
          "mispredict counts, two-phase JOIN (SWITCH then MERGE)",
          "[reftrace][divergence]") {
    PipeRun r(1);
    r.config.kernel_args[1] = 16;  // x2 = threshold (T = lanes 0-15 take "else")
    r.run(build_f1_shape());

    const WbRec* if_a = r.first(0, 10);
    const WbRec* if_b = r.first(0, 11);
    const WbRec* else_c = r.first(0, 12);
    const WbRec* next = r.first(0, 13);
    REQUIRE(if_a);
    REQUIRE(if_b);
    REQUIRE(else_c);
    REQUIRE(next);
    CAPTURE(if_a->issue_cycle, if_b->issue_cycle, else_c->issue_cycle, next->issue_cycle);

    // DP2: CSRRS@4, SETRPC@5 (doesn't read x1, back-to-back). BLT DOES read
    // x1 (rs1) -- a genuine RAW consumer of CSRRS's write, held to
    // CSRRS_E+10 = 14 (A1's scoreboard rule through the 4-stage ALU and the
    // arbiter's registered pulse), not the naive back-to-back +2 = 6;
    // SETRPC's one intervening independent slot only covers 1 of the 10
    // required cycles. So T_br=14 (see build_f1_shape()'s comment).
    // Divergent -> flush -> refill; first narrowed-path ("if A") ELIG =
    // T_br+12 = 26 (stamped unit-accept = E+4 = 30).
    CHECK(if_a->issue_cycle == 30);
    // Independent back-to-back "if B" (ELIG 27, stamped 31).
    CHECK(if_b->issue_cycle == 31);
    // DP3: JAL is judged @28 (back-to-back after if B). JOIN#1 is judged @
    // JAL_E+7 = 35 (JAL is a correctly-predicted unconditional jump: the
    // shadow clears at its EX3 resolve @35 and the SELECT @36 picks the
    // JOIN, no flush). JOIN_SWITCH -> flush -> refill; first switched-path
    // ("else C") ELIG = JOIN#1_E+12 = 47 (stamped 51). This is the
    // timing-sensitive proof that the JOIN actually redirected to the parked
    // group's other_pc: if the timing model failed to implement
    // JOIN_SWITCH's flush+redirect (e.g. treated JOIN as a plain no-op or
    // stubbed its resolve latency to 0), "else C" would either never execute
    // at all or issue at a materially different cycle.
    CHECK(else_c->issue_cycle == 51);
    // DP4: JOIN#2 is judged @ else_C_E+1 = 48 (back-to-back). JOIN_MERGE ->
    // no flush; reconverged "next" ELIG = JOIN#2_E+7 = 55 (stamped 59).
    CHECK(next->issue_cycle == 59);

    // branch_flushes: the divergent BLT (DP2) + JOIN_SWITCH (DP3) = 2. The
    // JAL (correctly predicted taken) and JOIN_MERGE (correctly resolved, no
    // flush) contribute 0. A 0-cycle-stubbed divergence unit (or one with
    // the mask-driven flush gate removed) would read 0 or 1 here, never 2 --
    // this is the primary claim this test is built to catch.
    CHECK(r.stats.branch_flushes == 2);
    // branch_mispredictions: the divergent BLT resolves to the SAME target
    // (pc+4) the static predictor guessed (forward => predicted not-taken),
    // so it is a mask-driven flush WITHOUT a direction misprediction (spec
    // sec 4.2's flagged-then-resolved ambiguity #3). JOIN never touches the
    // predictor (spec sec 2.6). JAL never mispredicts (its target is known
    // statically).
    CHECK(r.stats.branch_mispredictions == 0);
    // branch_predictions: only true is_branch resolutions count (the BLT and
    // the one executed JAL); JOIN is explicitly excluded.
    CHECK(r.stats.branch_predictions == 2);

    // Per-lane split sanity (functional-oracle, secondary to the cycle
    // checks above): T = lanes 0-15 took the else body, Mif = lanes 16-31
    // ran the if body -- proves the mask sequence M -> Mif -> Melse -> M
    // landed on the correct lanes, not just at the correct cycles.
    for (uint32_t lane = 0; lane < 16; ++lane) {
        CHECK(r.reg(0, lane, 10) == 0);
        CHECK(r.reg(0, lane, 12) == 333);
    }
    for (uint32_t lane = 16; lane < 32; ++lane) {
        CHECK(r.reg(0, lane, 10) == 111);
        CHECK(r.reg(0, lane, 12) == 0);
    }
}

TEST_CASE("RefTrace F2: uniform not-taken through the instrumented shape -- "
          "instrument-all overhead exact (reconverged @28 vs bare @20)",
          "[reftrace][divergence]") {
    PipeRun instrumented(1);
    instrumented.config.kernel_args[0] = 999;  // x1 (>= threshold -> not-taken)
    instrumented.config.kernel_args[1] = 16;   // x2 = threshold
    instrumented.run(build_f2_instrumented());

    PipeRun bare(1);
    bare.config.kernel_args[0] = 999;
    bare.config.kernel_args[1] = 16;
    bare.run(build_f2_bare());

    const WbRec* inst_next = instrumented.first(0, 13);
    const WbRec* bare_next = bare.first(0, 13);
    REQUIRE(inst_next);
    REQUIRE(bare_next);
    CAPTURE(inst_next->issue_cycle, bare_next->issue_cycle);

    // Doc-exact absolute ELIG cycles (this skeleton needs no CSRRS -- a
    // uniform condition is achievable directly from kernel_args, see
    // build_f2_instrumented()'s comment): SETRPC@4, BLT(uniform not-taken,
    // DP5)@5 -> EX3 resolve @12, correct -> "if A"@12 -> "if B"@13 -> JAL@14
    // -> JOIN(empty stack, DP4 no-op)@21 -> reconverged "next"@28 (stamped
    // 32). Bare: BLT@4 -> "if A"@11 -> "if B"@12 -> JAL@13 -> "next"@20
    // (stamped 24).
    CHECK(inst_next->issue_cycle == 32);
    CHECK(bare_next->issue_cycle == 24);

    // The 8-cycle delta = SETRPC's own issue slot (+1) + JOIN's issue slot
    // (+1) + JOIN's 6-cycle shadow bubble (+6: the pick at E+1 sets the
    // shadow, the EX3 resolve at E+7 clears it, the SELECTs E+2..E+7 are
    // refused) -- irreducible even though JOIN never redirects here (it
    // always enters the shadow at issue, spec sec 2.6 policy note 4). A
    // 0-cycle-stubbed JOIN shadow would collapse this to a 2-cycle delta,
    // not 8 -- this is the timing-sensitive assertion (values alone would
    // pass trivially under the oracle: the architectural result is identical
    // either way).
    CHECK(inst_next->issue_cycle - bare_next->issue_cycle == 8);

    CHECK(instrumented.stats.branch_flushes == 0);
    CHECK(instrumented.stats.branch_mispredictions == 0);
    CHECK(bare.stats.branch_flushes == 0);
}

TEST_CASE("RefTrace F1 negative control: uniform runtime condition through a "
          "divergence-CAPABLE binary produces zero flushes, guarding against "
          "divergence machinery leaking into uniform execution",
          "[reftrace][divergence]") {
    // Reuses build_f1_shape() -- the EXACT same divergence-capable binary as
    // the F1 test above (CSRRS lane_id feeding a genuinely per-lane BLT,
    // SETRPC-armed, JOIN-terminated) -- with threshold=0 so BLT(lane_id<0)
    // is uniformly false for all 32 lanes. This is a stronger guard-rail
    // than F2 alone: F2's uniformity is baked in by construction (kernel_args
    // never vary by lane), whereas this exercises the ACTUAL taken_mask==0
    // classifier path on a genuine per-lane CSR read that simply happens to
    // agree everywhere.
    PipeRun r(1);
    r.config.kernel_args[1] = 0;  // x2 = 0 -> BLT(lane_id<0) always false
    r.run(build_f1_shape());

    CHECK(r.stats.branch_flushes == 0);
    CHECK(r.stats.branch_mispredictions == 0);

    const WbRec* next = r.first(0, 13);
    REQUIRE(next);
    CAPTURE(next->issue_cycle);

    // BLT still READS x1 (rs1) as its own operand even though it resolves
    // not-taken -- the RAW dependency on CSRRS's write is about the operand
    // read, not the branch direction, so T_br=14 here too (see the F1 test's
    // comment / build_f1_shape()'s comment for the derivation). Expected via
    // the same +7/+1 "correct resolve" formula used throughout this file:
    // CSRRS@4, SETRPC@5, BLT(T_br=14, correct, uniform not-taken) ->
    // "if A"@T_br+7=21 -> "if B"@22 -> JAL@23 -> JOIN(empty stack, no-op)
    // @JAL_E+7=30 -> "next"@JOIN_E+7=37 (stamped 41).
    CHECK(next->issue_cycle == 41);

    // Cross-check against F2's OWN instrumented number. F2's BLT reads x1
    // from kernel_args (pre-existing state that was never "issued" by a
    // dynamic instruction), so it has NO RAW wait at all and matches the
    // doc's literal T_br=5; this skeleton's BLT reads a CSRRS-produced x1
    // and is RAW-bound to CSRRS_E+10=14, nine cycles later than F2's
    // T_br=5. That +9 is the entire structural difference between the two
    // skeletons (one mandatory setup instruction, whose consumer must wait
    // out the full scoreboard latency rather than just occupy an issue
    // slot); confirming it holds exactly is the guard against divergence
    // machinery leaking ANY extra overhead beyond that difference into an
    // otherwise-uniform run.
    PipeRun f2(1);
    f2.config.kernel_args[0] = 999;
    f2.config.kernel_args[1] = 16;
    f2.run(build_f2_instrumented());
    const WbRec* f2_next = f2.first(0, 13);
    REQUIRE(f2_next);
    CAPTURE(f2_next->issue_cycle);
    CHECK(next->issue_cycle == f2_next->issue_cycle + 9);
}

// ---------------------------------------------------------------------------
// F3 -- nested 2-deep divergence. Stack pop-order/peak-depth is an
// architectural (FunctionalModel) claim -- the timing model's WbRec stream
// cannot observe it directly (JOIN/SETRPC/branches never write a GPRF
// register), so this half drives FunctionalModel directly (mirrors
// test_divergence_functional.cpp's established pattern). The doc explicitly
// flags F3's absolute cycles as "spot," not exact, so the timing half below
// checks branch_flushes plus a handful of the pinned relative offsets rather
// than the full table.
//
// Program (outer if/else; inner if/else nested in the outer's not-taken
// side): x1=lane_id; x2=16 (outer threshold, kernel_args[1]); x3=24 (inner
// threshold, kernel_args[2]). To = lanes 0-15 (outer taken -> outer_else).
// M&~To = lanes 16-31 continue into the inner region. Ti = lanes 16-23
// (inner taken, within the active 16-31 -> inner_else). M&~To&~Ti = lanes
// 24-31 (inner_if, the peak-narrowing region, mask depth 2).
// ---------------------------------------------------------------------------
TEST_CASE("RefTrace F3: nested 2-deep divergence -- stack pop-order and peak "
          "depth (functional)",
          "[reftrace][divergence]") {
    SimConfig config;
    config.num_warps = 1;
    config.start_pc = 0;
    config.kernel_args[1] = 16;  // x2 = outer threshold
    config.kernel_args[2] = 24;  // x3 = inner threshold
    FunctionalModel model(config);

    std::vector<uint32_t> prog;
    prog.push_back(CSRRS(1, isa::CSR_LANE_ID));           // 0: 0x00
    size_t setrpc_o_idx = prog.size();
    prog.push_back(0);                                     // 1: 0x04 SETRPC Jo (patched)
    size_t blt_o_idx = prog.size();
    prog.push_back(0);                                     // 2: 0x08 BLT outer (patched)
    size_t setrpc_i_idx = prog.size();
    prog.push_back(0);                                     // 3: 0x0c SETRPC Ji (patched)
    size_t blt_i_idx = prog.size();
    prog.push_back(0);                                     // 4: 0x10 BLT inner (patched)
    prog.push_back(ADDI(14, 0, 1));                         // 5: 0x14 inner_if
    size_t jal_i_idx = prog.size();
    prog.push_back(0);                                     // 6: 0x18 j Ji (patched)
    size_t inner_else_idx = prog.size();
    prog.push_back(ADDI(15, 0, 2));                         // 7: 0x1c inner_else
    size_t join_i_idx = prog.size();
    prog.push_back(JOIN());                                 // 8: 0x20 JOIN(Ji)
    size_t jal_o_idx = prog.size();
    prog.push_back(0);                                      // 9: 0x24 j Jo (patched)
    size_t outer_else_idx = prog.size();
    prog.push_back(ADDI(16, 0, 3));                          // 10: 0x28 outer_else
    size_t join_o_idx = prog.size();
    prog.push_back(JOIN());                                  // 11: 0x2c JOIN(Jo)
    prog.push_back(ADDI(17, 0, 4));                           // 12: 0x30 next
    prog.push_back(ECALL());                                  // 13: 0x34

    prog[setrpc_o_idx] = SETRPC(static_cast<int32_t>((join_o_idx - setrpc_o_idx) * 4));
    prog[blt_o_idx] = BLT(1, 2, static_cast<int32_t>((outer_else_idx - blt_o_idx) * 4));
    prog[setrpc_i_idx] = SETRPC(static_cast<int32_t>((join_i_idx - setrpc_i_idx) * 4));
    prog[blt_i_idx] = BLT(1, 3, static_cast<int32_t>((inner_else_idx - blt_i_idx) * 4));
    prog[jal_i_idx] = JAL(0, static_cast<int32_t>((join_i_idx - jal_i_idx) * 4));
    prog[jal_o_idx] = JAL(0, static_cast<int32_t>((join_o_idx - jal_o_idx) * 4));

    f_load_program(model, prog);
    auto events = f_run_warp(model, 0);
    REQUIRE_FALSE(model.is_panicked());
    REQUIRE(events.size() == 16);

    // Peak depth 2: while BOTH Eo and Ei are pushed, the active mask is the
    // intersection of their complements (lanes 24-31) -- only possible if
    // two entries are simultaneously in effect (a single-entry/overflowing
    // stack could never produce this narrower mask).
    CHECK(events[2].div_outcome == DivergenceOutcome::DIVERGE_PUSH);   // bne_o
    CHECK(events[2].active_mask == F_FULL_MASK);
    CHECK(events[4].div_outcome == DivergenceOutcome::DIVERGE_PUSH);   // bne_i
    CHECK(events[4].active_mask == f_lane_mask(16, 31));
    CHECK(events[5].active_mask == f_lane_mask(24, 31));  // inner_if: PEAK narrowing

    // Pop order: Ei (inner, pushed second) merges FIRST (event 9), Eo
    // (outer, pushed first) merges LAST (event 13) -- LIFO, not FIFO.
    CHECK(events[7].div_outcome == DivergenceOutcome::JOIN_SWITCH);   // JOIN(Ji)#1
    CHECK(events[7].active_mask == f_lane_mask(24, 31));
    CHECK(events[8].active_mask == f_lane_mask(16, 23));              // inner_else
    CHECK(events[9].div_outcome == DivergenceOutcome::JOIN_MERGE);    // JOIN(Ji)#2 -- Ei popped
    CHECK(events[9].active_mask == f_lane_mask(16, 23));
    CHECK(events[10].active_mask == f_lane_mask(16, 31));             // restored to M&~To

    CHECK(events[11].div_outcome == DivergenceOutcome::JOIN_SWITCH);  // JOIN(Jo)#1
    CHECK(events[11].active_mask == f_lane_mask(16, 31));
    CHECK(events[12].active_mask == f_lane_mask(0, 15));               // outer_else
    CHECK(events[13].div_outcome == DivergenceOutcome::JOIN_MERGE);   // JOIN(Jo)#2 -- Eo popped
    CHECK(events[13].active_mask == f_lane_mask(0, 15));
    CHECK(events[14].active_mask == F_FULL_MASK);                      // fully reconverged

    for (uint32_t lane = 0; lane < 16; ++lane) {
        CHECK(model.register_file().read(0, lane, 16) == 3);   // outer_else ran
        CHECK(model.register_file().read(0, lane, 14) == 0);   // inner_if never ran
        CHECK(model.register_file().read(0, lane, 15) == 0);   // inner_else never ran
    }
    for (uint32_t lane = 16; lane < 24; ++lane) {
        CHECK(model.register_file().read(0, lane, 15) == 2);   // inner_else ran
        CHECK(model.register_file().read(0, lane, 14) == 0);
    }
    for (uint32_t lane = 24; lane < 32; ++lane) {
        CHECK(model.register_file().read(0, lane, 14) == 1);   // inner_if ran
        CHECK(model.register_file().read(0, lane, 15) == 0);
    }
    for (uint32_t lane = 0; lane < 32; ++lane) {
        CHECK(model.register_file().read(0, lane, 17) == 4);   // next: all lanes
    }
}

TEST_CASE("RefTrace F3: nested 2-deep divergence -- spot timing "
          "(branch_flushes and the pinned relative refill offsets)",
          "[reftrace][divergence]") {
    PipeRun r(1);
    r.config.kernel_args[1] = 16;
    r.config.kernel_args[2] = 24;

    std::vector<uint32_t> prog;
    prog.push_back(CSRRS(1, isa::CSR_LANE_ID));
    size_t setrpc_o_idx = prog.size();
    prog.push_back(0);
    size_t blt_o_idx = prog.size();
    prog.push_back(0);
    size_t setrpc_i_idx = prog.size();
    prog.push_back(0);
    size_t blt_i_idx = prog.size();
    prog.push_back(0);
    prog.push_back(ADDI(14, 0, 1));  // inner_if
    size_t jal_i_idx = prog.size();
    prog.push_back(0);
    size_t inner_else_idx = prog.size();
    prog.push_back(ADDI(15, 0, 2));  // inner_else
    size_t join_i_idx = prog.size();
    prog.push_back(JOIN());
    size_t jal_o_idx = prog.size();
    prog.push_back(0);
    size_t outer_else_idx = prog.size();
    prog.push_back(ADDI(16, 0, 3));  // outer_else
    size_t join_o_idx = prog.size();
    prog.push_back(JOIN());
    prog.push_back(ADDI(17, 0, 4));  // next
    prog.push_back(ECALL());

    prog[setrpc_o_idx] = SETRPC(static_cast<int32_t>((join_o_idx - setrpc_o_idx) * 4));
    prog[blt_o_idx] = BLT(1, 2, static_cast<int32_t>((outer_else_idx - blt_o_idx) * 4));
    prog[setrpc_i_idx] = SETRPC(static_cast<int32_t>((join_i_idx - setrpc_i_idx) * 4));
    prog[blt_i_idx] = BLT(1, 3, static_cast<int32_t>((inner_else_idx - blt_i_idx) * 4));
    prog[jal_i_idx] = JAL(0, static_cast<int32_t>((join_i_idx - jal_i_idx) * 4));
    prog[jal_o_idx] = JAL(0, static_cast<int32_t>((join_o_idx - jal_o_idx) * 4));

    r.run(prog);

    const WbRec* inner_if = r.first(0, 14);
    const WbRec* outer_else = r.first(0, 16);
    const WbRec* next = r.first(0, 17);
    REQUIRE(inner_if);
    REQUIRE(outer_else);
    REQUIRE(next);
    CAPTURE(inner_if->issue_cycle, outer_else->issue_cycle, next->issue_cycle);

    // Doc's F3 chain, with bne_o's T_bro corrected from the naive
    // "+1 back-to-back" to the RAW-bound CSRRS_E+10=14 (bne_o reads x1;
    // see the F1 test's comment / build_f1_shape()'s comment for why this
    // dominates over SETRPC's single intervening independent slot).
    // bne_i, unlike bne_o, has NO additional RAW wait -- by the time it
    // executes, CSRRS's write resolved many cycles earlier, so it issues
    // back-to-back right after SETRPC Ji like an ordinary independent op
    // (ELIG cycles throughout):
    // SETRPC Jo@5, bne_o(T_bro=14, RAW-bound) (DP2 +12 flush) -> SETRPC Ji@26,
    // bne_i@27 (DP2 +12 flush) -> inner_if@39 (=bne_i+12) -> j Ji@40 ->
    // JOIN(Ji)#1@47 (=j Ji+7) (DP3 +12 flush) -> inner_else@59 (=JOIN1+12) ->
    // JOIN(Ji)#2@60 -> j Jo@67 (=JOIN2+7) -> JOIN(Jo)#1@74 (DP3 +12 flush) ->
    // outer_else@86 (=JOIN1_Jo+12) -> JOIN(Jo)#2@87 -> next@94 (stamped 98).
    CHECK(inner_if->issue_cycle == 43);    // ELIG 39, stamped +4
    CHECK(outer_else->issue_cycle == 90);  // ELIG 86, stamped +4
    CHECK(next->issue_cycle == 98);        // ELIG 94, stamped +4

    // Two divergent branches (bne_o, bne_i) + two JOIN_SWITCHes = 4, exactly
    // as the doc pins ("branch_flushes += 4"). The two JOIN_MERGEs and the
    // two JALs contribute 0.
    CHECK(r.stats.branch_flushes == 4);
}

TEST_CASE("RefTrace F4: two-warp interleave -- W1 absorbs W0's divergence "
          "bubbles (total_cycles strictly less than the serial sum)",
          "[reftrace][divergence]") {
    constexpr uint32_t kChainLen = 20;
    constexpr uint32_t kPoolBase = 21;
    constexpr uint32_t kPoolSize = 8;

    // ---- solo W0: the F1 divergent shape alone ---------------------------
    PipeRun w0(1);
    w0.config.kernel_args[1] = 16;
    w0.run(build_f1_shape());
    REQUIRE(w0.total_cycles > 0);

    // ---- solo W1: the same independent ALU chain alone, no dispatch ------
    std::vector<uint32_t> w1_solo_prog;
    for (uint32_t i = 0; i < kChainLen; ++i)
        w1_solo_prog.push_back(ADDI(kPoolBase + (i % kPoolSize), 0, static_cast<int32_t>(i)));
    w1_solo_prog.push_back(ECALL());
    PipeRun w1(1);
    w1.run(w1_solo_prog);
    REQUIRE(w1.total_cycles > 0);

    // ---- combined: warp 0 takes the F1 shape, warp 1 takes the chain -----
    // Dispatch on CSR_WARP_ID (warp-invariant within a warp -- always a
    // UNIFORM_BRANCH, never divergent, never touches the divergence
    // accounting the F1/F3 tests exercise).
    std::vector<uint32_t> combined;
    combined.push_back(CSRRS(9, isa::CSR_WARP_ID));
    size_t beq_idx = combined.size();
    combined.push_back(0);  // BEQ x9,x0,-> w0_path (patched)
    for (uint32_t i = 0; i < kChainLen; ++i)
        combined.push_back(ADDI(kPoolBase + (i % kPoolSize), 0, static_cast<int32_t>(i)));
    size_t skip_idx = combined.size();
    combined.push_back(0);  // JAL x0,-> ecall (patched, skips w0_path)
    size_t w0_start = combined.size();
    combined.push_back(CSRRS(1, isa::CSR_LANE_ID));
    size_t setrpc_idx = combined.size();
    combined.push_back(0);  // SETRPC -> join (patched)
    size_t blt_idx = combined.size();
    combined.push_back(0);  // BLT -> else (patched)
    combined.push_back(ADDI(10, 0, 111));
    combined.push_back(ADDI(11, 0, 222));
    size_t jal_idx = combined.size();
    combined.push_back(0);  // JAL -> join (patched)
    size_t else_idx = combined.size();
    combined.push_back(ADDI(12, 0, 333));
    size_t join_idx = combined.size();
    combined.push_back(JOIN());
    combined.push_back(ADDI(13, 0, 444));
    size_t ecall_idx = combined.size();
    combined.push_back(ECALL());

    combined[beq_idx] = BEQ(9, 0, static_cast<int32_t>((w0_start - beq_idx) * 4));
    combined[skip_idx] = JAL(0, static_cast<int32_t>((ecall_idx - skip_idx) * 4));
    combined[setrpc_idx] = SETRPC(static_cast<int32_t>((join_idx - setrpc_idx) * 4));
    combined[blt_idx] = BLT(1, 2, static_cast<int32_t>((else_idx - blt_idx) * 4));
    combined[jal_idx] = JAL(0, static_cast<int32_t>((join_idx - jal_idx) * 4));

    PipeRun both(2);
    both.config.kernel_args[1] = 16;
    both.run(combined);
    REQUIRE(both.total_cycles > 0);

    CAPTURE(w0.total_cycles, w1.total_cycles, both.total_cycles);
    // The core A7-style latency-hiding claim (spec sec 11 Principle 4)
    // applied to divergence instead of a divide: running both warps
    // together costs strictly less than the serial sum, because the
    // round-robin scheduler (spec sec 4.3) fills W0's shadow/refill idle
    // slots with W1's independent, branch-free chain. A timing model that
    // didn't actually interleave (serialized warps instead of round-robin
    // issuing) would produce combined >= w0 + w1. Paired with F1/F3's
    // exact-cycle checks above (a 0-cycle-stubbed divergence unit would
    // trivially satisfy this weaker inequality too).
    CHECK(both.total_cycles < w0.total_cycles + w1.total_cycles);

    // Warp 0's divergent path still reaches full reconvergence under
    // interleaving (not just in isolation).
    for (uint32_t lane = 0; lane < 16; ++lane) CHECK(both.reg(0, lane, 12) == 333);
    for (uint32_t lane = 16; lane < 32; ++lane) CHECK(both.reg(0, lane, 10) == 111);
    // Warp 1's chain ran every pool register to its final value.
    for (uint32_t i = kChainLen - kPoolSize; i < kChainLen; ++i)
        CHECK(both.reg(1, 0, kPoolBase + (i % kPoolSize)) == i);

    // The interleave claim is a pure scheduling one: neither warp issues a
    // memory op, so no LDST source ever contends for the writeback port and
    // no cycle of any of the three runs is frozen. A freeze would add cycles
    // to `both` alone and weaken the inequality above for a reason that has
    // nothing to do with round-robin interleaving.
    CHECK(w0.stats.fixed_writeback_preempted_cycles == 0);
    CHECK(w1.stats.fixed_writeback_preempted_cycles == 0);
    CHECK(both.stats.fixed_writeback_preempted_cycles == 0);
    CHECK(both.stats.writeback_frozen_cycles == 0);
}

// ---------------------------------------------------------------------------
// F5 -- divergent loop-exit (lane-varying trip count). The reference's
// program carries a loop-carried RAW dependency: "loop: ADD body; SETRPC
// exit; bne notdone,loop" reads the just-written counter, so the exit
// branch is RAW-bound to the body's scoreboard clear (an ALU producer's
// clear is visible to the ELIG scan at producer_E+10, spec sec 4.7/8, doc
// A1), not to its back-to-back slot. This variant keeps a REAL per-lane trip
// count (lanes P=0-15 run 2 iterations, Q=16-31 run 1) and pads the loop
// body with two independent filler instructions between the counter write
// and SETRPC/branch; after each flush refill the lone warp is on the
// three-of-five fetch cadence (doc P1), so the padded body's SETRPC lands at
// body+5 and the branch's natural slot at body+6 -- but the branch is
// RAW-bound to body+10 either way. That term sits entirely in the loop body
// and leaves the DP2/DP3/P4-mispredict refill arithmetic under test
// untouched.
//
// Because a real trip counter also needs a one-time per-lane init (CSRRS
// lane_id -> SLT -> ADDI, itself a short RAW chain with its own, uninteresting
// setup-only stalls), this test does NOT hand-derive an absolute cycle for
// the loop's start. Instead it measures the first iteration's body-issue
// cycle directly (B1, via its own WbRec) and asserts every subsequent cycle
// as a DELTA from B1/B2 using the DP2/DP3/DP4/P4-mispredict formulas --
// exactly the scenario's actual timing claims, without needing to predict
// the setup chain's stall count by hand.
// ---------------------------------------------------------------------------
TEST_CASE("RefTrace F5: divergent loop-exit -- mask/stack walk (functional)",
          "[reftrace][divergence]") {
    SimConfig config;
    config.num_warps = 1;
    config.start_pc = 0;
    config.kernel_args[1] = 16;  // x2 = threshold (P = lanes 0-15, 2 iters)
    FunctionalModel model(config);

    std::vector<uint32_t> prog;
    prog.push_back(CSRRS(1, isa::CSR_LANE_ID));  // 0: x1 = lane_id
    prog.push_back(SLT(4, 1, 2));                // 1: x4 = (lane_id < 16)
    prog.push_back(ADDI(3, 4, 1));               // 2: x3 = 1 + x4 (remaining iters)
    size_t loop_idx = prog.size();
    prog.push_back(ADDI(3, 3, -1));               // 3: loop: x3 -= 1 (body)
    prog.push_back(ADDI(8, 0, 1));                 // 4: filler1 (independent)
    prog.push_back(ADDI(9, 0, 2));                 // 5: filler2 (independent)
    size_t setrpc_idx = prog.size();
    prog.push_back(0);                              // 6: SETRPC exit (patched)
    size_t bne_idx = prog.size();
    prog.push_back(0);                              // 7: BNE x3,x0,loop (patched)
    size_t exit_idx = prog.size();
    prog.push_back(JOIN());                         // 8: exit: JOIN
    prog.push_back(ADDI(20, 0, 777));                // 9: next
    prog.push_back(ECALL());                          // 10

    prog[setrpc_idx] = SETRPC(static_cast<int32_t>((exit_idx - setrpc_idx) * 4));
    prog[bne_idx] = BNE(3, 0, static_cast<int32_t>((loop_idx - bne_idx) * 4));

    f_load_program(model, prog);
    auto events = f_run_warp(model, 0);
    REQUIRE_FALSE(model.is_panicked());

    // Locate the events by decoded type/pc rather than a fixed index, since
    // this walk is easier to read that way.
    std::vector<size_t> bne_events, join_events, body_events;
    for (size_t i = 0; i < events.size(); ++i) {
        if (events[i].decoded.type == InstructionType::BRANCH) bne_events.push_back(i);
        if (events[i].decoded.type == InstructionType::JOIN) join_events.push_back(i);
        if (events[i].pc == loop_idx * 4) body_events.push_back(i);
    }
    REQUIRE(bne_events.size() == 2);   // exactly 2 dynamic branch resolutions
    REQUIRE(join_events.size() == 2);  // exit JOIN: SWITCH then MERGE
    REQUIRE(body_events.size() == 2);  // exactly 2 loop iterations total

    // iter1 body runs under the FULL mask (divergence hasn't happened yet).
    CHECK(events[body_events[0]].active_mask == F_FULL_MASK);
    // bne#1: DIVERGENT (mixed trip counts) -- pushes one entry, active
    // narrows to Q (the exiting lanes fall through to the exit JOIN first).
    CHECK(events[bne_events[0]].div_outcome == DivergenceOutcome::DIVERGE_PUSH);
    CHECK(events[join_events[0]].div_outcome == DivergenceOutcome::JOIN_SWITCH);
    CHECK(events[join_events[0]].active_mask == f_lane_mask(16, 31));  // Q at entry
    // iter2 body runs ONLY under P (the continuing lanes) -- Q is parked.
    CHECK(events[body_events[1]].active_mask == f_lane_mask(0, 15));
    // bne#2: uniform (only P active, and all P lanes now agree: exit).
    CHECK(events[bne_events[1]].div_outcome == DivergenceOutcome::UNIFORM_BRANCH);
    CHECK(events[join_events[1]].div_outcome == DivergenceOutcome::JOIN_MERGE);
    CHECK(events[join_events[1]].active_mask == f_lane_mask(0, 15));  // P at entry

    // Fully reconverged tail.
    CHECK(events.back().pc != 0);  // sanity: walk actually advanced
    CHECK(model.register_file().read(0, 0, 20) == 777);
    for (uint32_t lane = 0; lane < 32; ++lane)
        CHECK(model.register_file().read(0, lane, 20) == 777);  // ALL lanes reconverged
}

TEST_CASE("RefTrace F5: divergent loop-exit -- key-cycle relative offsets "
          "(DP2/DP3/P4-mispredict) and branch_flushes",
          "[reftrace][divergence]") {
    PipeRun r(1);
    r.config.kernel_args[1] = 16;

    std::vector<uint32_t> prog;
    prog.push_back(CSRRS(1, isa::CSR_LANE_ID));
    prog.push_back(SLT(4, 1, 2));
    prog.push_back(ADDI(3, 4, 1));
    size_t loop_idx = prog.size();
    prog.push_back(ADDI(3, 3, -1));
    prog.push_back(ADDI(8, 0, 1));
    prog.push_back(ADDI(9, 0, 2));
    size_t setrpc_idx = prog.size();
    prog.push_back(0);
    size_t bne_idx = prog.size();
    prog.push_back(0);
    size_t exit_idx = prog.size();
    prog.push_back(JOIN());
    prog.push_back(ADDI(20, 0, 777));
    prog.push_back(ECALL());

    prog[setrpc_idx] = SETRPC(static_cast<int32_t>((exit_idx - setrpc_idx) * 4));
    prog[bne_idx] = BNE(3, 0, static_cast<int32_t>((loop_idx - bne_idx) * 4));

    r.run(prog);

    auto x3_writes = r.all(0, 3);
    REQUIRE(x3_writes.size() == 3);  // init + iter1 body + iter2 body (P-lanes only)
    const uint64_t b1 = x3_writes[1]->issue_cycle;  // iter1 body (mask M)
    const uint64_t b2 = x3_writes[2]->issue_cycle;  // iter2 body (mask P only)
    CAPTURE(b1, b2);

    // DP2 + DP3 chain, anchored on the MEASURED first-iteration body cycle
    // (sidesteps hand-deriving the one-time CSRRS->SLT->ADDI setup chain's
    // own stall, which is not part of this scenario's claim; ELIG cycles):
    // body(B1) -> filler1(B1+1) -> filler2(B1+2) -> SETRPC (B1+3, or B1+5 on
    // the three-of-five cadence after a refill) -> bne#1(B1+10: the
    // counter's RAW clear, not the back-to-back slot, binds) -> DIVERGENT
    // flush -> JOIN(exit)#1 is judged @ bne1+12 = B1+22 -> JOIN_SWITCH flush
    // -> iter2 body is judged @ JOIN1+12 = B1+34.
    // This is the direct, timing-sensitive proof of the DP2+DP3 refill: a
    // 0-cycle-stubbed flush (or a missing redirect) would make iter2's body
    // issue back-to-back or not at all, never exactly 34 cycles later.
    CHECK(b2 == b1 + 34);

    const WbRec* next = r.first(0, 20);
    REQUIRE(next);
    CAPTURE(next->issue_cycle);
    // iter2: body(B2) -> filler1'(B2+1) -> filler2'(B2+2) -> SETRPC'(B2+5)
    // -> bne#2(B2+10, the same RAW-bound slot as bne#1). bne#2 is a UNIFORM
    // backward branch predicted taken (static direction predictor) but
    // architecturally not-taken (the remaining P lanes now agree: exit) --
    // an ordinary P4 direction misprediction, +12 refill -> JOIN(exit)#2
    // is judged @ bne2+12 = B2+22. JOIN_MERGE (no flush) -> reconverged
    // "next" is judged @ JOIN2+7 = B2+29.
    CHECK(next->issue_cycle == b2 + 29);

    // branch_flushes += 3: the divergent bne#1 (DP2), the JOIN_SWITCH (DP3),
    // and the ordinary uniform loop-exit mispredict bne#2 (P4) -- exactly as
    // the doc pins, regardless of the setup-chain's own (uninteresting)
    // stall cost.
    CHECK(r.stats.branch_flushes == 3);

    // Only bne#2 (uniform, predicted-taken, actually not-taken) counts as a
    // misprediction. bne#1 diverges (DIVERGE_PUSH): a divergent branch
    // executes BOTH directions, so direction misprediction is meaningless
    // for it and it credits branch_flushes only -- counting it would make
    // the stat depend on branch direction (backward diverging branches
    // predict taken, then get forced to the fall-through side first). This
    // matches the doc's F5 narrative and trace_and_perf_counters.md
    // ("divergence flushes are not conflated into branch_mispredictions").
    CHECK(r.stats.branch_mispredictions == 1);
}

// ---------------------------------------------------------------------------
// F5-multi: iterative JOIN multi-merge drain (spec sec 2.6/4.2). The functional
// model drains all same-rpc spent entries atomically at execute, but the timing
// model charges the RAM-backed reconvergence stack's cost of ONE CYCLE PER
// DRAINED ENTRY: a JOIN_MERGE popping N entries holds the ALU N-1 extra cycles
// at resolve. This test builds ONE ragged-loop skeleton and runs it two ways,
// differing ONLY in the number of divergent iterations (hence the number of
// same-rpc entries the final exit JOIN merges):
//   * N=2: three trip-count groups (lanes run 3 / 2 / 1 iterations) -> the loop
//          diverges on iterations 1 AND 2, stacking two same-rpc entries; the
//          exit JOIN's final resolution is a JOIN_MERGE that pops BOTH.
//   * N=1: two trip-count groups (lanes run 3 / 1 iterations) -> diverges only
//          on iteration 1; the exit JOIN's final MERGE pops a single entry.
// Both share the IDENTICAL last-iteration exit tail (body -> 2 fillers ->
// SETRPC -> uniform mispredicted bne -> JOIN -> reconverged "next"), so the
// delta from the last loop-body issue to the reconverged "next" issue isolates
// exactly the merge's hold: it must be EXACTLY ONE CYCLE longer for N=2 than
// for N=1 (= the modelled extra stack pop). A model that folded a multi-merge
// into one cycle (the pre-FIX behaviour) would make the two deltas equal.
// ---------------------------------------------------------------------------
TEST_CASE("RefTrace F5-multi: iterative JOIN multi-merge charges one cycle per "
          "drained entry (N=2 exit JOIN holds exactly 1 cycle longer than N=1)",
          "[reftrace][divergence]") {
    // Shared ragged-loop skeleton. x2/x3 (kernel_args[1]/[2]) are the two
    // trip-count thresholds; the counter x6 = 1 + (lane<x2) + (lane<x3) lands
    // in {1,2,3} (three groups) or {1,3} (two groups) depending on whether the
    // thresholds differ. Two independent fillers between the body and the
    // branch absorb part of the counter's RAW-clear wait, leaving the bne
    // RAW-bound at body+7 (mirrors the F5 test's padded-body construction).
    auto build = []() {
        std::vector<uint32_t> prog;
        prog.push_back(CSRRS(1, isa::CSR_LANE_ID));  // 0: x1 = lane_id
        prog.push_back(SLT(4, 1, 2));                // 1: x4 = lane < x2
        prog.push_back(SLT(5, 1, 3));                // 2: x5 = lane < x3
        prog.push_back(ADDI(6, 4, 1));               // 3: x6 = x4 + 1
        prog.push_back(ADD(6, 6, 5));                // 4: x6 += x5  -> {1,2,3}
        size_t loop_idx = prog.size();
        prog.push_back(ADDI(6, 6, -1));               // 5: loop: body x6 -= 1
        prog.push_back(ADDI(8, 0, 1));                // 6: filler1 (independent)
        prog.push_back(ADDI(9, 0, 2));                // 7: filler2 (independent)
        size_t setrpc_idx = prog.size();
        prog.push_back(0);                            // 8: SETRPC exit (patched)
        size_t bne_idx = prog.size();
        prog.push_back(0);                            // 9: BNE x6,x0,loop (patched)
        size_t exit_idx = prog.size();
        prog.push_back(JOIN());                       // 10: exit: JOIN
        prog.push_back(ADDI(20, 0, 777));             // 11: next (reconverged)
        prog.push_back(ECALL());                      // 12
        prog[setrpc_idx] = SETRPC(static_cast<int32_t>((exit_idx - setrpc_idx) * 4));
        prog[bne_idx] = BNE(6, 0, static_cast<int32_t>((loop_idx - bne_idx) * 4));
        return prog;
    };

    // N=2: three groups {3,2,1 iterations} -> diverges twice -> exit merge pops 2.
    PipeRun n2(1);
    n2.config.kernel_args[1] = 11;  // x2 threshold
    n2.config.kernel_args[2] = 22;  // x3 threshold
    n2.run(build());

    // N=1: two groups {3,1 iterations} -> diverges once -> exit merge pops 1.
    PipeRun n1(1);
    n1.config.kernel_args[1] = 16;  // x2 == x3 -> only two distinct groups
    n1.config.kernel_args[2] = 16;
    n1.run(build());

    // Scenario shape: N=2 stacks two same-rpc entries (two divergent branches,
    // two JOIN_SWITCHes) merged by ONE final JOIN_MERGE; N=1 stacks one.
    CHECK(n2.stats.divergent_branches == 2);
    CHECK(n2.stats.join_switches == 2);
    CHECK(n2.stats.join_merges == 1);   // merge RESOLUTIONS, not entries popped
    CHECK(n1.stats.divergent_branches == 1);
    CHECK(n1.stats.join_switches == 1);
    CHECK(n1.stats.join_merges == 1);

    // Peak stack depth is the tell that N=2 really stacked two entries.
    CHECK(n2.stats.divergence_stack_peak == 2);
    CHECK(n1.stats.divergence_stack_peak == 1);

    auto n2_bodies = n2.all(0, 6);
    auto n1_bodies = n1.all(0, 6);
    const WbRec* n2_next = n2.first(0, 20);
    const WbRec* n1_next = n1.first(0, 20);
    REQUIRE(n2_next);
    REQUIRE(n1_next);
    REQUIRE(n2_bodies.size() >= 1);
    REQUIRE(n1_bodies.size() >= 1);

    // Last loop-body issue (the final iteration, group A only in both runs) ->
    // reconverged "next" issue. The exit tail is structurally identical, so any
    // difference is the JOIN merge's hold.
    const uint64_t n2_delta = n2_next->issue_cycle - n2_bodies.back()->issue_cycle;
    const uint64_t n1_delta = n1_next->issue_cycle - n1_bodies.back()->issue_cycle;
    CAPTURE(n1_delta, n2_delta);

    // THE claim: the N=2 exit JOIN holds exactly one extra cycle (the modelled
    // second stack pop) relative to the N=1 control.
    CHECK(n2_delta == n1_delta + 1);

    // Absolute deltas per the DP4/P4 formula (ELIG cycles; last body B ->
    // filler1 B+1 -> filler2 B+2 -> SETRPC B+5 -> bne B+10 (the counter's
    // RAW clear, not the back-to-back slot, binds; uniform, predicted-taken
    // but actually not-taken -> P4 mispredict +12) -> JOIN B+22 ->
    // JOIN_MERGE: N=1 resolves +7 -> next B+29; N=2 holds one extra pop ->
    // next B+30).
    CHECK(n1_delta == 29);
    CHECK(n2_delta == 30);

    // Both runs fully reconverge (every lane reaches "next").
    for (uint32_t lane = 0; lane < 32; ++lane) {
        CHECK(n2.reg(0, lane, 20) == 777);
        CHECK(n1.reg(0, lane, 20) == 777);
    }
}

// ---------------------------------------------------------------------------
// Warp-divergence: the memory-path mask mirror (coalescer residual seed
// §5.2, gather-buffer completion §5.2.1, and the TimingModel snapshot's
// fully_coalesced/WRITEBACK_WAIT mirrors around build_cycle_snapshot()'s
// ~1139/~1190 checks) reached through a REAL divergent kernel driven by
// SETRPC/JOIN and a genuine per-lane branch, rather than a hand-built
// DispatchInput/TraceEvent.
// ---------------------------------------------------------------------------
TEST_CASE("RefTrace/Divergence end-to-end: a divergent LW retires via masked "
          "gather completion, and its dependent instruction is not blocked "
          "forever (divergent load never hangs, driven by a real kernel)",
          "[reftrace][divergence][coalescing][gather_buffer]") {
    PipeRun r(1);
    r.config.kernel_args[1] = 16;  // x2 = threshold: lanes 0-15 -> else, lanes 16-31 -> LW
    r.config.kernel_args[3] = 4;   // x4 = 4 (MUL multiplier: address = lane_id*4)
    r.run(build_divergent_load_shape(), /*max_cycles=*/2000);

    // Regression guard: if the gather buffer's completion check compared
    // filled_count against WARP_SIZE instead of popcount(expected_mask), the
    // divergent LW -- only 16 lanes (16..31)
    // are active for it -- would NEVER complete: its writeback would never
    // reach the arbiter, x10's scoreboard-pending bit would never clear, and
    // the dependent "ADD x13,x10,x0" could never issue (the ordinary RAW
    // scoreboard gate, spec §8), so ECALL would never execute and the run
    // would consume the entire max_cycles budget. Both WbRecs existing,
    // well inside the budget, is therefore the load-bearing, non-oracle-
    // carried signal -- the architectural register VALUE would be correct
    // under the functional-model oracle even if the timing model hung.
    const WbRec* load_wb = r.first(0, 10);
    const WbRec* dependent_wb = r.first(0, 13);
    REQUIRE(load_wb);
    REQUIRE(load_wb->source_unit == ExecUnit::LDST);
    REQUIRE(dependent_wb);
    REQUIRE(r.total_cycles < 500);  // nowhere near the 2000-cycle hang budget

    // The mirrored fully_coalesced/histogram accounting (spec §5.2): all 16
    // active lanes' addresses (lane_id*4 + 1024 for lane_id in [16,31], i.e.
    // byte offsets 1088..1148) fall within the single 128-byte line 8, so
    // the coalescer issues exactly ONE line request for this, the kernel's
    // only load. This genuinely discriminates a masked residual seed from a
    // leaked (unmasked) one: an unmasked seed would additionally pull in
    // lanes 0-15's untouched TraceEvent.mem_addresses slots (default 0,
    // line 0 -- see build_divergent_load_shape()'s comment for why the
    // +1024 offset makes this separation deliberate) and require a SECOND
    // line request, so total_line_requests would read 2, not 1.
    REQUIRE(r.stats.unique_lines_histogram[0] == 1);
    REQUIRE(r.stats.total_line_requests == 1);

    // Warp-divergence observability counters (spec sec 2.6;
    // resources/trace_and_perf_counters.md Warp Divergence). This program's
    // shape is exactly one SETRPC-armed BLT (lanes 0-15 taken -> else, lanes
    // 16-31 not-taken -> the divergent LW) and exactly one JOIN, executed by
    // a single resident warp: SETRPC issues once; the BLT's taken mask
    // (lanes 0-15) is a proper, nonempty subset of the active mask, so it
    // resolves as DIVERGE_PUSH (divergent_branches); the not-taken group
    // (16-31) runs first and its trailing JAL lands directly on JOIN, whose
    // stack top matches this JOIN's own address with a nonempty other_mask
    // (the parked 0-15 group) -> JOIN_SWITCH; the switched-in else group
    // re-executes the SAME JOIN with other_mask now cleared -> JOIN_MERGE,
    // draining the stack to empty. One push, one switch, one merge, zero
    // no-ops, and the stack never holds more than the single pushed entry.
    CHECK(r.stats.setrpc_issued == 1);
    CHECK(r.stats.divergent_branches == 1);
    CHECK(r.stats.join_switches == 1);
    CHECK(r.stats.join_merges == 1);
    CHECK(r.stats.join_nops == 0);
    CHECK(r.stats.divergence_stack_peak == 1);
}
