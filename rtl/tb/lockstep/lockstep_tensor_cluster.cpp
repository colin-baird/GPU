// lockstep_tensor_cluster — random lockstep cosim for
// rtl/core/tensor_core_cluster.sv (ladder rung L3, rtl/CLAUDE.md), plus the
// directed schedule probes that pin the cluster's timing constants at its own
// edges.
//
// REFERENCE: THE SIM'S `TensorUnit` OBJECT ITSELF. Every other lockstep in this
// tree compares a Verilated sub-unit against a contract model written from the
// spec. This one compares the whole cluster against
// sim/src/timing/tensor_unit.cpp — the object, stepped one logical cycle at a
// time through seed_next/accept/evaluate/commit, exactly as the timing model
// steps it. That is only possible at cluster scope: TensorUnit is the mirror of
// the WHOLE orchestrator plus the array plus TMEM, so no sub-unit boundary has
// a counterpart in it. What the comparison therefore carries is not "the RTL is
// a legal schedule" but "the RTL is the timing model's schedule", op for op and
// cycle for cycle, under stimulus no workload produces.
//
// THE FOUR THINGS THE SIM OBJECT PUBLISHES, AND WHERE EACH IS COMPARED:
//   current_fifo_size() / current_fifo_pushes()  -> size_q / pushes_q / full_q
//   current_smem_owned() / next_smem_acquire()   -> smem_owned_q / smem_acquire
//   current_tmemrd_port_conflict(parity, 3)      -> drain_parity_valid_q /
//                                                   drain_parity_q
//   the FIFO-head completion (pushes - size)     -> comp_valid / comp_warp /
//                                                   comp_op
// The completion identity is not read off a private field: completions are
// serialized through the FIFO head in arrival order (spec §4.6.1), so the Nth
// completion IS the Nth accepted op, and comparing the full stream is what
// makes PER-WARP IN-ORDER COMPLETION — the wait_group contract — a checked
// property rather than an assumed one.
//
// AT MOST ONE COMPLETION PER CYCLE is structural on the wire — `comp_valid` is
// one bit — so the failure it could actually have is the opposite one: a cycle
// on which two ops are due and one is silently DROPPED. That is what the
// end-of-scenario `retires != ops.size()` check catches, and it is why the
// check exists rather than being left to the per-cycle comparison, which would
// happily agree that nothing fired on a cycle where nothing was expected.
//
// THE PARITY STATUS IS COMPARED WITH `cycles_ahead = 3`, THE PUBLISHED
// LOOKAHEAD (spec §4.3: the lookahead is the distance from the gate's
// evaluation rank to the admitted TMEMRD's row query, and the RTL scheduler
// evaluates it live in its SELECT rank). The registered expectation for logical
// cycle T is what the flops hold after T's edge, i.e. what the status carries
// during T+1, which describes the accumulate read of T+4. After stepping the
// sim for T its logical_cycle_ holds T, and
// current_tmemrd_port_conflict(p, 3) queries T + 1 + 3 = T + 4 — so the same
// predicate the timing model uses answers at the phase this status is
// published, and no constant is transcribed.
//
// THE STANDING INVARIANT (spec §4.3, tensor_mem.sv's header): TMEMRD traffic
// admitted by the issue gate NEVER sees rd_stall. The gate is modelled here
// exactly as the scheduler models it — poll the cluster's own parity status,
// defer a candidate whose row parity it names, and let an admitted candidate
// arrive at the TMEM port PARITY_LOOKAHEAD registered edges later. Every
// admitted request is then required to be granted on its
// first presented cycle. The gate is the harness's, deliberately: the real §4.3
// gate lives in the issue stage, which has no RTL yet, and modelling it is an
// explicit non-goal of this round rather than an oversight.
//
// AND ITS VIOLATING CONTROL. --invert-tmemrd-gate flips the admission rule so
// that ONLY colliding candidates are presented. The run then requires rd_stall
// to fire at least once and FAILS if it never does — without that arm, a DUT
// that tied rd_stall low would pass the invariant unconditionally.
//
// NO SHIM ANYWHERE. The reference's completion stream is compared cycle for
// cycle, unshifted, for every op class. A move's TMEM row write is presented at
// C+1 and its completion fires there — tensor_mem's overwrite port is depth 1
// and the drive lands on the sequencer's completion cycle (tensor_drain.sv,
// "THE MOVE WRITE PATH") — and that is the cycle the timing model produces too,
// so there is nothing to carry on top.
//
// THE SMEM SIDE IS A STUB, IDENTICAL FOR BOTH SIDES. The scratchpad returns the
// address-keyed seeded bytes the L2 replays use, so the tile the array
// multiplies and the tile the functional oracle expects are the same function
// of the same address. `smem_port_busy_q` is tied low, which is what the
// reference sees too: a standalone TensorUnit with no SharedMemoryUnit wired
// reports the read ports free. A TMEMLD's own grant window — it may not start
// until ownership is COMMITTED, and its burst may not overlap a fill — is fully
// exercised by that arrangement; the §5.7 contract against a real
// SharedMemoryUnit belongs to the future SMEM cluster.
//
// WHAT THE DIRECTED PROBES ADD. Four of the invariants under test are
// statements about ABSOLUTE cycle counts, and a lockstep against the sim cannot
// pin them: if both sides were wrong the same way the comparison would still
// pass. They are therefore also measured at the cluster's edges from nothing
// but the spec's constants — the S+25 completion offset, the DIM-cycle
// steady-state cadence, the two move-interleave bubbles (10 and 20), and a
// move's own S+2 completion offset — in probe_schedule_invariants() below.
//
// ---------------------------------------------------------------------
// THE COMPOSITION CORNER THE `tmemld-after-blocked-move` SCENARIO NAMES
//
// A TMEMLD sitting immediately behind a move whose own start is blocked (a
// TMEMZ waiting on the TMMA ahead of it) is the one shape at which the
// sequencer's commit lead and the streamer's request lookahead could disagree
// about what "next to start" means, and it is reachable only where the two are
// composed — which is this node.
//
// THE MECHANISM. tensor_seq commits a move up to TENSOR_RD_LEAD cycles before
// its start ("COMMIT LEAD FOLLOWS PHYSICAL BINDING"), which pops it from
// tensor_stage's admit queue early, so tensor_stage's admit-queue head names
// the TMEMLD before the move ahead of it has actually started. The sim's
// `compute_needs_smem_request()` keys the same term on `fifo_[scheduled_count]`,
// the START cursor, which advances exactly at the start cycle. The grant is
// REGISTERED, so one cycle of lead on the request would become one cycle of
// lead on ownership and one cycle of lead on the TMEMLD's burst — the cluster
// running ahead of the timing model.
//
// `start_gap` (tensor_seq -> tensor_stage) is what closes it: it is high on
// [take, S] INCLUSIVE, so through a led commit's whole window the streamer's
// TMEMLD clause is suppressed and the request keys on the START cursor exactly
// as the model does. The scenario stays registered under its own name because
// the wire's absence is not otherwise observable: no L2 replay drives this path
// (every TMEM_OVW in the three shipped captures is a TMEMZ), and tensor_stage's
// own L3 compares against a contract model with no schedule cursor to disagree
// with.
#include "Vtensor_core_cluster.h"
#include "verilated.h"

#include "lockstep_harness.h"
#include "lockstep_storms.h"
#include "lockstep_support.h"
#include "stall_pin.h"

#include "gpu_sim/functional/alu.h"
#include "gpu_sim/functional/tensor_memory.h"
#include "gpu_sim/stats.h"
#include "gpu_sim/timing/tensor_unit.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <functional>
#include <iostream>
#include <map>
#include <optional>
#include <random>
#include <set>
#include <sstream>
#include <string>
#include <vector>

// The cluster takes the §4.7 freeze as TC_STALL_REPL identical replicas --
// one per freeze-domain consumer, the array's dot-product units included (the RTL's
// FREEZE map). Every replica carries the same level and all must be driven.
template <>
struct rtl_replay::StallReplicas<Vtensor_core_cluster> {
    static constexpr int kBits = rtl_replay::kTensorClusterStallReplicas;
};

namespace {

using namespace rtl_lockstep;
using rtl_replay::generated_byte;
using rtl_replay::generated_tile;
using rtl_replay::generated_tmemld_row;
using rtl_replay::Tile32;
using rtl_replay::Tile8;

// tensor_pkg geometry and schedule constants. Every one of them is also the
// sim's (gpu_sim types.h / SimConfig defaults), which is what lets a single
// stimulus drive both sides.
constexpr unsigned DIM = gpu_sim::TENSOR_ARRAY_DIM;              // 16
// The scratchpad's bank count and TMEM's column count are DIFFERENT numbers,
// and only TMEM's is gpu_sim::TMEM_BANKS. A bank row is SMEM_BANKS words
// (tensor_pkg::SMEM_BANKS, the sim's SimConfig::shared_mem_banks default); a
// TMEM row is TMEM_COLS INT32 accumulators, which is what makes a TMEMLD
// burst TMEM_COLS / SMEM_BANKS bank rows rather than one.
constexpr unsigned SMEM_BANKS = 16;
constexpr unsigned TMEM_COLS = gpu_sim::TMEM_BANKS;              // 32
constexpr uint32_t ROW_BYTES = SMEM_BANKS * 4u;                  // 64
constexpr uint32_t TILE_BYTES = DIM * DIM;                       // 256
constexpr uint32_t TMEM_ROWS = 512;
constexpr uint32_t FIFO_DEPTH = 128;
constexpr uint32_t SMEM_BYTES = 32u * 1024u;
constexpr unsigned RMW_PIPE = 3;
// The in-array latency at the array's PORT (tensor_array.sv): the activation
// input register, the multiplier pipe and the adder-tree ranks.
constexpr uint64_t ARRAY_IN_STAGE = 1;
constexpr uint64_t MAC_PIPE = 3;
constexpr uint64_t SUM_PIPE = 2;
constexpr uint64_t ARRAY_LAT = ARRAY_IN_STAGE + MAC_PIPE + SUM_PIPE;   // 6
constexpr uint64_t TMMA_LAT = DIM + ARRAY_LAT + RMW_PIPE;              // 25
constexpr uint64_t MOVE_LAT = 1;
// tensor_stage's read-out depth, and the lead the sequencer therefore commits
// a TMMA and a TMEMZ with.
constexpr uint64_t RD_LEAD = 3;
// Every fill fetches both tiles: 2 * (tile bytes / bank-row bytes) aligned
// bank-row reads, always.
constexpr uint64_t FILL_READS = 2ull * (TILE_BYTES / ROW_BYTES);        // 8
// A TMEMLD's burst: one TMEM row is TMEM_COLS INT32 words and one bank-row read
// delivers SMEM_BANKS of them (spec §2.2.1), so the move reads this many
// aligned bank rows on consecutive cycles from its start.
constexpr uint64_t BURST_BEATS = TMEM_COLS / SMEM_BANKS;                // 2
// tensor_mem's overwrite port is depth 1: a row driven at X is PRESENTED at
// X+1, and the drive lands on the move's chain point, so the row write -- and
// the completion pulse with it -- trails the chain point by one cycle for
// both move classes (tensor_drain.sv, "THE MOVE WRITE PATH").
constexpr uint64_t OVW_PORT_DEPTH = 1;
// A move's CHAIN POINT is S + MOVE_LAT for a TMEMZ, which reads no scratchpad,
// and S + BURST_BEATS for a TMEMLD, whose SMEM window is its whole burst; the
// overwrite write -- and the completion pulse with it -- lands one cycle later
// in both cases.
constexpr uint64_t MOVE_COMPLETION_OFFSET = MOVE_LAT + OVW_PORT_DEPTH;
constexpr uint64_t TMEMLD_COMPLETION_OFFSET = BURST_BEATS + OVW_PORT_DEPTH;
// Spec §4.3's published lookahead: the distance from the cycle the row-parity
// gate is evaluated to the cycle the admitted TMEMRD presents its row query.
// The RTL scheduler evaluates the gate live in its SELECT rank, three
// registered edges ahead of the ALU face cycle that carries the query, so
// `tensor_drain` publishes three ahead and this harness's modelled gate reads
// it at the same distance.
constexpr uint64_t PARITY_LOOKAHEAD = 3;
constexpr int RD_LATENCY = 2;
constexpr uint64_t PUSHES_MODULUS = 1ull << 9;

enum class OpKind { TMMA, TMEMLD, TMEMZ };

uint32_t op_code(OpKind kind) {
    switch (kind) {
        case OpKind::TMEMLD: return 1;
        case OpKind::TMEMZ:  return 2;
        default:             return 0;
    }
}

gpu_sim::InstructionType sim_type(OpKind kind) {
    switch (kind) {
        case OpKind::TMEMLD: return gpu_sim::InstructionType::TMEM_LOAD;
        case OpKind::TMEMZ:  return gpu_sim::InstructionType::TMEM_ZERO;
        default:             return gpu_sim::InstructionType::TMMA;
    }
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

// A TMEM row (TMEM_COLS accumulators) and one scratchpad bank row
// (SMEM_BANKS words) are different shapes; keeping them as distinct types is
// what keeps the burst arithmetic honest.
using Row32 = std::array<uint32_t, gpu_sim::TMEM_BANKS>;
using SmemRow = std::array<uint32_t, SMEM_BANKS>;

std::string hex_row(const Row32& row) {
    std::ostringstream out;
    out << std::hex;
    for (unsigned c = 0; c < TMEM_COLS; c++) {
        out << (c == 0 ? "" : ",") << row[c];
    }
    return out.str();
}

// One generated op, with the architectural effect the functional oracles say it
// has. Values never travel with the stimulus: the tiles are recomputed from the
// same address-keyed generator the scratchpad stub serves.
struct Op {
    OpKind kind = OpKind::TMMA;
    uint32_t warp = 0;
    uint32_t row = 0;
    bool hi = false;
    uint32_t a_base = 0;
    uint32_t b_base = 0;
    uint64_t arrive = 0;   // earliest logical cycle it may be dispatched
    Tile32 product{};      // TMMA
    Row32 overwrite{};     // TMEMLD / TMEMZ

    uint64_t packed() const {
        return pack_cmd(op_code(kind), warp, row, hi, a_base, b_base);
    }
};

void resolve_values(Op& op, uint32_t seed) {
    if (op.kind == OpKind::TMMA) {
        const Tile8 a = generated_tile(seed, op.a_base);
        const Tile8 b = generated_tile(seed, op.b_base);
        op.product = gpu_sim::execute_tmma_tile(a, b);
    } else if (op.kind == OpKind::TMEMLD) {
        op.overwrite = generated_tmemld_row(seed, op.a_base);
    } else {
        op.overwrite = Row32{};
    }
}

// Applies one op's architectural effect to the functional TMEM oracle, in the
// order the cluster presents it: a TMMA's DIM rows ascending, a move's single
// row. Drains never overlap and writes never re-order (a TMMA ahead of a move
// presents its last write at the move's S and one behind it presents its first
// 40 cycles after its own start, tensor_drain.sv's header), so op order IS
// write order.
void apply_to_oracle(gpu_sim::FunctionalTensorMemory& tmem, const Op& op) {
    if (op.kind == OpKind::TMMA) {
        for (unsigned k = 0; k < DIM; k++) {
            tmem.accumulate_half(op.row + k, op.hi, op.product[k].data());
        }
    } else {
        tmem.load_row(op.row, op.overwrite);
    }
}

// ---------------------------------------------------------------------------
// The scratchpad stub
//
// One aligned bank row of address-keyed seeded bytes. Both sides see it: the
// DUT reads the bytes, and the oracle above recomputes the same tile from the
// same addresses, so the two agree by construction rather than by a side
// channel.
// ---------------------------------------------------------------------------
SmemRow smem_row(uint32_t seed, uint32_t address) {
    SmemRow row{};
    for (unsigned w = 0; w < SMEM_BANKS; w++) {
        uint32_t word = 0;
        for (unsigned b = 0; b < 4; b++) {
            word |= static_cast<uint32_t>(
                        generated_byte(seed, address + w * 4u + b))
                    << (8 * b);
        }
        row[w] = word;
    }
    return row;
}

// ---------------------------------------------------------------------------
// The reference side: the sim's TensorUnit, stepped one logical cycle per call
// ---------------------------------------------------------------------------
class SimCluster {
public:
    explicit SimCluster()
        : unit_(DIM, FIFO_DEPTH, stats_, SMEM_BANKS, /*stage_pair_slots=*/2,
                MAC_PIPE, RMW_PIPE) {}

    // Committed queue occupancy, read at the phase a dispatcher reads it: the
    // §4.3 occupancy gate's own view.
    uint32_t size() const { return unit_.current_fifo_size(); }

    // One logical cycle. `accept` is the op dispatched this cycle, if any --
    // called from inside the tick and after seed_next(), mirroring the
    // production pull from the operand collector.
    bool step(const Op* accept, uint64_t cycle) {
        unit_.seed_next();
        if (accept != nullptr) {
            gpu_sim::DispatchInput input;
            input.decoded.type = sim_type(accept->kind);
            input.decoded.target_unit = gpu_sim::ExecUnit::TENSOR;
            input.decoded.tmma_hi = accept->hi;
            input.warp_id = accept->warp;
            input.trace.tensor_row = accept->row;
            input.trace.tensor_a_base = accept->a_base;
            input.trace.tensor_b_base = accept->b_base;
            unit_.accept(input, cycle);
        }
        unit_.evaluate();
        unit_.commit();
        const uint64_t done = unit_.current_fifo_pushes() - unit_.current_fifo_size();
        const bool fired = done > completed_;
        completed_ = done;
        return fired;
    }

    // The §4.3 issue gate's own query, with the scheduler's own cycles_ahead.
    bool conflict(uint32_t parity) const {
        return unit_.current_tmemrd_port_conflict(parity, PARITY_LOOKAHEAD);
    }
    bool owned() const { return unit_.current_smem_owned(); }
    bool acquire() const { return unit_.next_smem_acquire(); }
    uint64_t completed() const { return completed_; }

private:
    gpu_sim::Stats stats_;
    gpu_sim::TensorUnit unit_;
    uint64_t completed_ = 0;
};

// ---------------------------------------------------------------------------
// Stimulus
// ---------------------------------------------------------------------------
struct Inputs {
    bool disp_valid = false;
    uint64_t disp_cmd = 0;
    bool rd_valid = false;
    uint32_t rd_row = 0;
    SmemRow smem_data{};
};

void drive_cluster(Vtensor_core_cluster& dut, const Inputs& in) {
    dut.disp_valid_q = in.disp_valid ? 1 : 0;
    dut.disp_cmd_q = in.disp_cmd;
    dut.rd_valid_q = in.rd_valid ? 1 : 0;
    dut.rd_row_q = static_cast<uint16_t>(in.rd_row & 0xFFFu);
    dut.zero_start = 0;
    dut.smem_port_busy_q = 0;
    for (unsigned w = 0; w < SMEM_BANKS; w++) dut.smem_rd_data_q[w] = in.smem_data[w];
}

struct Scenario {
    std::string name;
    StallStormConfig stalls;
    size_t ops = 0;
    uint32_t num_warps = 4;
    unsigned tmemld_pct = 0;
    unsigned tmemz_pct = 0;
    unsigned max_gap = 0;
    // Share of TMMAs whose activation base repeats the previous one's.
    unsigned repeat_a_pct = 0;
    // Share of ops based past TMEM_ROWS, where spec §7.1 drops the write, the
    // read returns zero and the op still completes.
    unsigned clamp_pct = 0;
    // Share of cycles on which a TMEMRD candidate is offered to the modelled
    // §4.3 gate.
    unsigned tmemrd_pct = 0;
    // A DIRECTED op sequence ('M' = TMMA, 'L' = TMEMLD, 'Z' = TMEMZ), one
    // arrival per cycle from cycle 1. When set it replaces the random draw
    // entirely, so a scenario that names a specific composition corner is
    // reproducible from its name alone rather than from a seed.
    std::string directed;
};

// Constrained-random legal arrival stream. Warps matter at this boundary only
// through the TMEM rows they touch, so each warp gets its own row band and
// mixed-warp traffic is visible to the cluster as interleaved row streams.
// Bases are quantized to DIM: a drain walks DIM consecutive rows one per cycle,
// so two drains whose ranges PARTIALLY overlap could revisit a row inside
// tensor_mem's RMW pipe, which has neither forwarding nor an interlock; the
// partially overlapping case is rtl/tb/tensor_core_cluster/'s to hold.
// Operand bases are bank-row aligned, which is spec §4.6.1's C1 rule enforced
// at issue (PANIC_TENSOR_OPERAND_ALIGN).
std::vector<Op> generate_ops(const Scenario& scenario, uint32_t seed) {
    if (!scenario.directed.empty()) {
        std::vector<Op> directed;
        directed.reserve(scenario.directed.size());
        for (size_t i = 0; i < scenario.directed.size(); i++) {
            Op op;
            op.kind = scenario.directed[i] == 'M'   ? OpKind::TMMA
                      : scenario.directed[i] == 'L' ? OpKind::TMEMLD
                                                    : OpKind::TMEMZ;
            op.warp = static_cast<uint32_t>(i % scenario.num_warps);
            op.row = 32 + DIM * static_cast<uint32_t>(i);
            op.a_base = 0x1000;
            op.b_base = 0x2000 + ROW_BYTES * 2u * static_cast<uint32_t>(i);
            op.arrive = 1 + i;
            resolve_values(op, seed);
            directed.push_back(op);
        }
        return directed;
    }

    std::mt19937 rng(seed);
    std::uniform_int_distribution<unsigned> pct(0, 99);
    const uint32_t band = TMEM_ROWS / scenario.num_warps;

    std::vector<Op> ops;
    ops.reserve(scenario.ops);
    uint64_t cycle = 1;
    uint32_t last_a_base = 0;
    bool have_a_base = false;

    for (size_t i = 0; i < scenario.ops; i++) {
        Op op;
        const unsigned pick = pct(rng);
        if (pick < scenario.tmemld_pct) {
            op.kind = OpKind::TMEMLD;
        } else if (pick < scenario.tmemld_pct + scenario.tmemz_pct) {
            op.kind = OpKind::TMEMZ;
        } else {
            op.kind = OpKind::TMMA;
        }
        op.warp = std::uniform_int_distribution<uint32_t>(
            0, scenario.num_warps - 1)(rng);
        if (pct(rng) < scenario.clamp_pct) {
            op.row = TMEM_ROWS +
                     DIM * std::uniform_int_distribution<uint32_t>(0, 63)(rng);
        } else {
            const uint32_t slots = band / DIM;
            op.row = op.warp * band +
                     DIM * std::uniform_int_distribution<uint32_t>(
                               0, slots - 1)(rng);
        }
        op.hi = (pct(rng) & 1u) != 0;

        const uint32_t max_row = (SMEM_BYTES - TILE_BYTES) / ROW_BYTES;
        const auto pick_base = [&]() {
            return ROW_BYTES * std::uniform_int_distribution<uint32_t>(
                                   0, max_row)(rng);
        };
        op.b_base = pick_base();
        if (have_a_base && pct(rng) < scenario.repeat_a_pct) {
            op.a_base = last_a_base;
        } else {
            op.a_base = pick_base();
        }
        last_a_base = op.a_base;
        have_a_base = true;

        op.arrive = cycle;
        cycle += 1 + (scenario.max_gap == 0
                          ? 0u
                          : std::uniform_int_distribution<unsigned>(
                                0, scenario.max_gap)(rng));
        resolve_values(op, seed);
        ops.push_back(op);
    }
    return ops;
}

struct ScenarioResult {
    std::optional<Divergence> divergence;
    uint64_t logical = 0;
    uint64_t real = 0;
    uint64_t comparisons = 0;
    uint64_t frozen = 0;
    uint64_t tmma_ops = 0;
    uint64_t tmemld_ops = 0;
    uint64_t tmemz_ops = 0;
    uint64_t clamped_ops = 0;
    uint64_t completions = 0;
    uint64_t parity_live = 0;
    uint64_t rd_offered = 0;
    uint64_t rd_admitted = 0;
    uint64_t rd_deferred = 0;
    uint64_t rd_stall_hits = 0;
    uint64_t cadence_runs = 0;
    uint64_t tmem_rows_checked = 0;
    bool mutation_fired = false;
};

// One scenario: the cluster and the sim's TensorUnit stepped side by side, then
// a quiesced TMEM readback drain comparing the whole touched row set against
// the functional oracle.
ScenarioResult run_scenario(const Scenario& scenario, uint32_t seed,
                            Mutation mutation, bool invert_gate) {
    using Harness = LockstepHarness<Vtensor_core_cluster, Inputs>;

    ScenarioResult result;
    SimCluster sim;
    StallStorm stalls(scenario.stalls, seed ^ 0xC1057Eu);
    const std::vector<Op> ops = generate_ops(scenario, seed);

    gpu_sim::FunctionalTensorMemory oracle(TMEM_ROWS);
    std::set<uint32_t> touched_rows;
    for (const Op& op : ops) {
        if (op.kind == OpKind::TMMA) {
            for (unsigned k = 0; k < DIM; k++) touched_rows.insert(op.row + k);
        } else {
            touched_rows.insert(op.row);
        }
    }

    // ---- harness-visible state ---------------------------------------------
    uint64_t logical_now = 0;
    size_t next_op = 0;                 // oldest op not yet dispatched
    uint64_t accepts = 0;               // ops accepted through this cycle
    uint64_t retires = 0;               // completions fired through this cycle
    std::map<uint64_t, size_t> rtl_comp;  // RTL completion cycle -> op index
    std::set<uint64_t> grant_at;          // logical cycles a TMEMRD was granted
    std::map<uint64_t, uint32_t> planned_rd;  // execute cycle -> row
    std::optional<uint32_t> outstanding_rd;
    bool have_read = false;
    uint32_t last_read_addr = 0;
    uint64_t last_tmma_completion = 0;
    bool have_tmma_completion = false;
    std::mt19937 candidate_rng(seed ^ 0x7D511Fu);

    Harness::Config config;
    config.combinational_names = {"comp_valid", "comp_warp", "comp_op",
                                  "smem_acquire", "rd_stall"};
    config.registered_names = {"smem_owned_q", "drain_parity_valid_q",
                               "drain_parity_q", "size_q",
                               "pushes_q",      "full_q",
                               "rd_data_valid_q"};
    // The completion pulse and the ownership acquire are both gated by tick_en
    // (tensor_cmd_fe / tensor_stage headers, timing_discipline.md rows 16 and
    // 22): no decrement and no grant edge fires on a frozen cycle. `rd_stall`
    // deliberately does NOT fold the freeze (tensor_mem.sv's port contract), but
    // a single declared frozen value cannot restate a per-cycle prediction, so
    // the frozen-cycle half of the never-loses invariant is carried by the
    // run-level rd_stall_hits census below instead.
    config.frozen_combinational = {SignalValue::flag(false),
                                   SignalValue::dont_care(),
                                   SignalValue::dont_care(),
                                   SignalValue::flag(false),
                                   SignalValue::dont_care()};
    config.seed = seed;
    config.mutation = mutation;

    Harness::Callbacks callbacks;

    callbacks.stimulus = [&](std::mt19937& rng, uint64_t logical) -> Inputs {
        (void)rng;
        logical_now = logical;
        Inputs in;

        // The §4.3 tensor-FIFO occupancy gate, modelled as the scheduler models
        // it: the dispatch port is illegal while the queue is full, and the
        // scheduler is what makes that structurally impossible.
        if (next_op < ops.size() && logical >= ops[next_op].arrive &&
            sim.size() + 1 < FIFO_DEPTH) {
            in.disp_valid = true;
            in.disp_cmd = ops[next_op].packed();
        }

        // A TMEMRD admitted by the modelled gate two cycles ago arrives at the
        // TMEM port now; a denied one is re-presented unchanged, which is the
        // requester's half of the port contract.
        if (!outstanding_rd.has_value()) {
            const auto planned = planned_rd.find(logical);
            if (planned != planned_rd.end()) outstanding_rd = planned->second;
        }
        if (outstanding_rd.has_value()) {
            in.rd_valid = true;
            in.rd_row = *outstanding_rd;
        }

        // The scratchpad answers the address the cluster presented last cycle.
        if (have_read) in.smem_data = smem_row(seed, last_read_addr);

        // Freezes are worth most where an arrival, a completion and a live
        // parity slot can coincide.
        if (in.disp_valid || in.rd_valid) stalls.mark_event();
        return in;
    };

    callbacks.drive = drive_cluster;

    callbacks.reference = [&](const Inputs& in, Sample& comb, Sample& expect) {
        const uint64_t cycle = logical_now;

        // ---- step the sim one logical cycle ---------------------------------
        const Op* accepted = nullptr;
        if (in.disp_valid) accepted = &ops[next_op];
        const bool sim_completion = sim.step(accepted, cycle);
        if (accepted != nullptr) {
            switch (accepted->kind) {
                case OpKind::TMMA:   result.tmma_ops++;   break;
                case OpKind::TMEMLD: result.tmemld_ops++; break;
                case OpKind::TMEMZ:  result.tmemz_ops++;  break;
            }
            if (accepted->row >= TMEM_ROWS) result.clamped_ops++;
            next_op++;
        }
        if (sim_completion) {
            // Completions are serialized through the FIFO head in arrival
            // order, so the Nth completion is the Nth accepted op.
            const size_t index = static_cast<size_t>(sim.completed() - 1);
            rtl_comp[cycle] = index;
            apply_to_oracle(oracle, ops[index]);
        }

        // ---- the completion port --------------------------------------------
        const auto fires = rtl_comp.find(cycle);
        const bool comp_valid = fires != rtl_comp.end();
        comb[0] = SignalValue::flag(comp_valid);
        comb[1] = comp_valid ? SignalValue::scalar(ops[fires->second].warp)
                             : SignalValue::dont_care();
        comb[2] = comp_valid
                      ? SignalValue::scalar(op_code(ops[fires->second].kind))
                      : SignalValue::dont_care();
        if (comp_valid) {
            result.completions++;
            if (ops[fires->second].kind == OpKind::TMMA) {
                if (have_tmma_completion &&
                    cycle == last_tmma_completion + DIM) {
                    result.cadence_runs++;
                }
                last_tmma_completion = cycle;
                have_tmma_completion = true;
            }
        }

        comb[3] = SignalValue::flag(sim.acquire());
        // The never-loses invariant, as a per-cycle expectation: a request the
        // modelled gate admitted must be granted on the cycle it is presented.
        // Under the violating control the expectation is withdrawn and the
        // run-level census below carries the check instead.
        comb[4] = (!invert_gate && in.rd_valid) ? SignalValue::flag(false)
                                                : SignalValue::dont_care();

        // ---- the registered group, as held AFTER this cycle's edge ----------
        expect[0] = SignalValue::flag(sim.owned());
        const bool conflict_even = sim.conflict(0);
        const bool conflict_odd = sim.conflict(1);
        expect[1] = SignalValue::flag(conflict_even || conflict_odd);
        expect[2] = (conflict_even || conflict_odd)
                        ? SignalValue::flag(conflict_odd)
                        : SignalValue::dont_care();
        if (conflict_even || conflict_odd) result.parity_live++;

        if (in.disp_valid) accepts++;
        if (comp_valid) retires++;
        expect[3] = SignalValue::scalar(accepts - retires);
        expect[4] = SignalValue::scalar(accepts % PUSHES_MODULUS);
        expect[5] = SignalValue::flag((accepts - retires) == FIFO_DEPTH);
        // A grant at L presents its row during L + RD_LATENCY, and this group
        // is what the flops hold for cycle+1.
        expect[6] = SignalValue::flag(
            cycle + 1 >= static_cast<uint64_t>(RD_LATENCY) &&
            grant_at.count(cycle + 1 - RD_LATENCY) != 0);
    };

    callbacks.sample_combinational = [&](const Vtensor_core_cluster& dut,
                                         Sample& got) {
        const bool valid = dut.comp_valid != 0;
        got[0] = SignalValue::flag(valid);
        got[1] = valid ? SignalValue::scalar(dut.comp_warp)
                       : SignalValue::dont_care();
        got[2] = valid ? SignalValue::scalar(dut.comp_op)
                       : SignalValue::dont_care();
        got[3] = SignalValue::flag(dut.smem_acquire != 0);
        const bool stalled = dut.rd_stall != 0;
        got[4] = (!invert_gate && dut.rd_valid_q != 0)
                     ? SignalValue::flag(stalled)
                     : SignalValue::dont_care();

        // The freeze arrives as TC_STALL_REPL replicas of one level, so
        // replica 0 stands for all of them -- but only if they agree. A
        // harness that drove part of the vector would freeze part of the
        // cluster, and every property below would still hold on the half it
        // froze, so the agreement is checked rather than assumed.
        if (!rtl_replay::stall_uniform(dut)) {
            throw std::logic_error(
                "lockstep_tensor_cluster: the freeze vector is neither all "
                "replicas low nor all high");
        }
        const bool frozen = (dut.stall & 1u) != 0;
        if (stalled) result.rd_stall_hits++;
        if (frozen) return;

        // ---- the scratchpad stub's address latch ----------------------------
        if (dut.smem_rd_en != 0) {
            last_read_addr = static_cast<uint32_t>(dut.smem_rd_addr);
            have_read = true;
        }

        // ---- the modelled §4.3 TMEMRD issue gate ----------------------------
        // The status the cluster publishes DURING this cycle names the parity
        // of the accumulate read PARITY_LOOKAHEAD cycles from now -- which is
        // exactly when a candidate admitted now would read TMEM. A candidate
        // whose row parity it names is deferred; anything else is admitted and
        // must be granted.
        if (!outstanding_rd.has_value() &&
            planned_rd.count(logical_now + PARITY_LOOKAHEAD) == 0) {
            const unsigned draw =
                std::uniform_int_distribution<unsigned>(0, 99)(candidate_rng);
            if (draw < scenario.tmemrd_pct) {
                const uint32_t row = std::uniform_int_distribution<uint32_t>(
                    0, TMEM_ROWS - 1)(candidate_rng);
                const bool blocked = dut.drain_parity_valid_q != 0 &&
                                     ((dut.drain_parity_q != 0) ==
                                      ((row & 1u) != 0));
                result.rd_offered++;
                if (blocked != invert_gate) {
                    result.rd_deferred++;
                } else {
                    result.rd_admitted++;
                    planned_rd[logical_now + PARITY_LOOKAHEAD] = row;
                }
            }
        }

        // ---- grant detection -------------------------------------------------
        if (outstanding_rd.has_value() && !stalled) {
            grant_at.insert(logical_now);
            outstanding_rd.reset();
        }
    };

    callbacks.sample_registered = [&](const Vtensor_core_cluster& dut,
                                      Sample& got) {
        got[0] = SignalValue::flag(dut.smem_owned_q != 0);
        const bool status = dut.drain_parity_valid_q != 0;
        got[1] = SignalValue::flag(status);
        got[2] = status ? SignalValue::flag(dut.drain_parity_q != 0)
                        : SignalValue::dont_care();
        got[3] = SignalValue::scalar(dut.size_q);
        got[4] = SignalValue::scalar(dut.pushes_q);
        got[5] = SignalValue::flag(dut.full_q != 0);
        got[6] = SignalValue::flag(dut.rd_data_valid_q != 0);
    };

    callbacks.active = [](const Inputs& in) {
        return in.disp_valid || in.rd_valid;
    };

    // Long enough for every generated op to arrive, start and drain.
    const uint64_t budget =
        ops.back().arrive + ops.size() * (DIM + 2) + 2 * TMMA_LAT + 64;

    Harness harness(config, callbacks, stalls);
    result.divergence = harness.run(budget);
    result.logical = harness.logical_cycle();
    result.real = harness.real_cycle();
    result.comparisons = harness.comparisons();
    result.frozen = stalls.frozen_cycles();
    result.mutation_fired = harness.mutation_fired();
    if (result.divergence.has_value()) return result;

    // A scenario whose ops did not all retire compared a prefix and would
    // report a clean pass over it.
    if (retires != ops.size()) {
        result.divergence = Divergence{result.real, result.logical,
                                       "ops retired", std::to_string(ops.size()),
                                       std::to_string(retires)};
        return result;
    }
    stalls.self_check();

    // ---- the drain point: TMEM contents against the functional oracle -------
    // Quiesced first, so "no write is in flight for this row" -- the TMEMRD
    // driver contract -- is trivially true, and so that the readback measures
    // the settled image rather than a race.
    Vtensor_core_cluster& dut = harness.dut();
    drive_cluster(dut, Inputs{});
    rtl_replay::drive_stall(dut, false);
    const auto tick = [&]() {
        dut.clk = 0;
        dut.eval();
        dut.clk = 1;
        dut.eval();
    };
    for (int i = 0; i < static_cast<int>(RMW_PIPE) + RD_LATENCY + 4; i++) tick();

    std::vector<uint32_t> readback(touched_rows.begin(), touched_rows.end());
    for (uint32_t row : {0u, 1u, TMEM_ROWS - 1}) {
        if (touched_rows.count(row) == 0) readback.push_back(row);
    }
    for (uint32_t row : readback) {
        dut.rd_valid_q = 1;
        dut.rd_row_q = static_cast<uint16_t>(row & 0xFFFu);
        dut.clk = 0;
        dut.eval();
        if (dut.rd_stall != 0) {
            result.divergence =
                Divergence{result.real, result.logical,
                           "rd_stall (quiesced drain)", "0", "1"};
            return result;
        }
        dut.clk = 1;
        dut.eval();
        dut.rd_valid_q = 0;
        for (int i = 0; i < RD_LATENCY - 1; i++) tick();
        if (dut.rd_data_valid_q == 0) {
            result.divergence = Divergence{
                result.real, result.logical,
                "rd_data_valid_q (row " + std::to_string(row) + ")", "1", "0"};
            return result;
        }
        Row32 got{};
        for (unsigned c = 0; c < TMEM_COLS; c++) got[c] = dut.rd_data_q[c];
        const Row32 want = oracle.read_row(row);
        if (got != want) {
            result.divergence =
                Divergence{result.real, result.logical,
                           "tmem row " + std::to_string(row), hex_row(want),
                           hex_row(got)};
            return result;
        }
        result.tmem_rows_checked++;
    }
    return result;
}

// ===========================================================================
// Directed schedule probes
//
// Absolute cycle counts a lockstep cannot pin: if the RTL and the timing model
// were wrong the same way, comparing them would still pass. These measure the
// cluster's own edges against the spec's constants and nothing else.
// ===========================================================================
struct ProbeResult {
    std::vector<uint64_t> read_cycles;
    std::vector<uint32_t> read_addrs;
    std::vector<std::pair<uint64_t, uint32_t>> completions;  // cycle, op code
};

ProbeResult probe(const std::vector<Op>& ops, uint64_t cycles, uint32_t seed) {
    ProbeResult out;
    Vtensor_core_cluster dut;
    Inputs idle;
    dut.rst_n = 0;
    rtl_replay::drive_stall(dut, false);
    drive_cluster(dut, idle);
    for (int i = 0; i < 2; i++) {
        dut.clk = 0;
        dut.eval();
        dut.clk = 1;
        dut.eval();
    }
    dut.rst_n = 1;

    bool have_read = false;
    uint32_t last_addr = 0;
    size_t next_op = 0;
    for (uint64_t cycle = 0; cycle < cycles; cycle++) {
        Inputs in;
        if (next_op < ops.size() && cycle >= ops[next_op].arrive) {
            in.disp_valid = true;
            in.disp_cmd = ops[next_op].packed();
        }
        if (have_read) in.smem_data = smem_row(seed, last_addr);
        drive_cluster(dut, in);
        dut.clk = 0;
        dut.eval();
        if (dut.smem_rd_en != 0) {
            out.read_cycles.push_back(cycle);
            out.read_addrs.push_back(static_cast<uint32_t>(dut.smem_rd_addr));
            last_addr = static_cast<uint32_t>(dut.smem_rd_addr);
            have_read = true;
        }
        if (dut.comp_valid != 0) {
            out.completions.emplace_back(cycle,
                                         static_cast<uint32_t>(dut.comp_op));
        }
        dut.clk = 1;
        dut.eval();
        if (in.disp_valid) next_op++;
    }
    return out;
}

Op make_tmma(uint32_t warp, uint32_t row, uint32_t a_base, uint32_t b_base,
             uint64_t arrive, uint32_t seed) {
    Op op;
    op.kind = OpKind::TMMA;
    op.warp = warp;
    op.row = row;
    op.a_base = a_base;
    op.b_base = b_base;
    op.arrive = arrive;
    resolve_values(op, seed);
    return op;
}

Op make_move(OpKind kind, uint32_t warp, uint32_t row, uint32_t a_base,
             uint64_t arrive, uint32_t seed) {
    Op op;
    op.kind = kind;
    op.warp = warp;
    op.row = row;
    op.a_base = a_base;
    op.arrive = arrive;
    resolve_values(op, seed);
    return op;
}

struct ProbeReport {
    std::optional<Divergence> divergence;
    uint64_t tmma_offset = 0;
    uint64_t cadence = 0;
    uint64_t move_offset = 0;
    uint64_t tmemz_bubble = 0;
    uint64_t tmemld_bubble = 0;
};

ProbeReport probe_schedule_invariants(uint32_t seed) {
    ProbeReport report;
    const auto fail = [&](const std::string& what, const std::string& want,
                          const std::string& got) {
        report.divergence = Divergence{0, 0, what, want, got};
        return report;
    };

    // ---- S + TENSOR_TMMA_LAT, measured at the edges ------------------------
    // A lone TMMA into an idle cluster. Its fill is the only scratchpad traffic
    // there is, so the fill start F and its length n are read straight off
    // smem_rd_en; the start gate puts the tile's start at S = F + n
    // (operands fully resident, spec §4.6.1), and the uniform completion rule
    // puts the completion at S + TENSOR_TMMA_LAT. A cluster that completed in
    // zero cycles, or that started its stream before the fill finished, misses
    // this by construction.
    {
        const std::vector<Op> ops{make_tmma(0, 0x20, 0x0000, 0x1000, 1, seed)};
        const ProbeResult run = probe(ops, 4 * TMMA_LAT, seed);
        if (run.read_cycles.size() != 2 * (TILE_BYTES / ROW_BYTES)) {
            return fail("lone TMMA fill length (aligned bank-row reads)",
                        std::to_string(2 * (TILE_BYTES / ROW_BYTES)),
                        std::to_string(run.read_cycles.size()));
        }
        for (size_t i = 1; i < run.read_cycles.size(); i++) {
            if (run.read_cycles[i] != run.read_cycles[i - 1] + 1) {
                return fail("lone TMMA fill (consecutive read cycles)",
                            std::to_string(run.read_cycles[i - 1] + 1),
                            std::to_string(run.read_cycles[i]));
            }
        }
        if (run.completions.size() != 1) {
            return fail("lone TMMA completions", "1",
                        std::to_string(run.completions.size()));
        }
        const uint64_t start =
            run.read_cycles.front() + run.read_cycles.size();
        report.tmma_offset = run.completions[0].first - start;
        if (report.tmma_offset != TMMA_LAT) {
            return fail("TMMA completion offset from its start",
                        std::to_string(TMMA_LAT),
                        std::to_string(report.tmma_offset));
        }
    }

    // ---- the DIM-cycle steady-state cadence --------------------------------
    // Three TMMAs sharing an activation tile, arriving as fast as the dispatch
    // port allows. Their activation streams abut, so their completions land exactly
    // DIM apart -- the property the staging buffer's second pair slot exists to
    // buy. A cluster that serialized fill behind stream would space them by the
    // fill length as well.
    {
        std::vector<Op> ops{make_tmma(0, 0x20, 0x0000, 0x1000, 1, seed),
                            make_tmma(1, 0x40, 0x0000, 0x1080, 2, seed),
                            make_tmma(2, 0x60, 0x0000, 0x1100, 3, seed)};
        const ProbeResult run = probe(ops, 6 * TMMA_LAT, seed);
        if (run.completions.size() != 3) {
            return fail("back-to-back TMMA completions", "3",
                        std::to_string(run.completions.size()));
        }
        report.cadence = run.completions[1].first - run.completions[0].first;
        if (report.cadence != DIM ||
            run.completions[2].first - run.completions[1].first != DIM) {
            return fail("back-to-back TMMA completion cadence",
                        std::to_string(DIM), std::to_string(report.cadence));
        }
    }

    // ---- a move's own completion offset ------------------------------------
    // A lone TMEMLD. Its burst is BURST_BEATS reads at consecutive bank rows
    // from its start cycle S -- the only scratchpad accesses in the run -- and
    // its TMEM row write is presented at S + BURST_BEATS + OVW_PORT_DEPTH, with
    // the completion firing there.
    {
        const std::vector<Op> ops{
            make_move(OpKind::TMEMLD, 3, 0x11, 0x0200, 1, seed)};
        const ProbeResult run = probe(ops, 4 * TMMA_LAT, seed);
        if (run.read_cycles.size() != BURST_BEATS) {
            return fail("lone TMEMLD scratchpad reads (one burst)",
                        std::to_string(BURST_BEATS),
                        std::to_string(run.read_cycles.size()));
        }
        for (uint64_t k = 0; k < BURST_BEATS; k++) {
            const uint32_t want = 0x0200u + static_cast<uint32_t>(k) *
                                                static_cast<uint32_t>(ROW_BYTES);
            if (run.read_addrs[static_cast<size_t>(k)] != want) {
                return fail("TMEMLD burst address", std::to_string(want),
                            std::to_string(
                                run.read_addrs[static_cast<size_t>(k)]));
            }
            if (run.read_cycles[static_cast<size_t>(k)] !=
                run.read_cycles[0] + k) {
                return fail("TMEMLD burst beat spacing", "consecutive cycles",
                            "a gap");
            }
        }
        if (run.completions.size() != 1) {
            return fail("lone TMEMLD completions", "1",
                        std::to_string(run.completions.size()));
        }
        report.move_offset = run.completions[0].first - run.read_cycles[0];
        if (report.move_offset != TMEMLD_COMPLETION_OFFSET) {
            return fail("TMEMLD completion offset from its first burst cycle",
                        std::to_string(TMEMLD_COMPLETION_OFFSET),
                        std::to_string(report.move_offset));
        }
    }

    // ---- the two move-interleave bubbles -----------------------------------
    // Three arms over one base schedule: two TMMAs sharing an activation tile,
    // with nothing / a TMEMZ / a TMEMLD interposed. A move breaks the cadence
    // chain -- the second tile chains on the move's COMPLETION instead of on
    // the previous tile's start -- and pays the whole tile latency again.
    //
    // TMEMZ. It starts at the first tile's C and completes at C + MOVE_LAT, and
    // the tile behind it is ORDER-bound there (a TMEMZ blocks no fill, so its
    // operands have been resident for tens of cycles). The last completion
    // therefore moves from S0 + DIM + TMMA_LAT to C + MOVE_LAT + TMMA_LAT:
    //     TMMA_LAT + MOVE_LAT - DIM = 25 + 1 - 16 = 10.
    //
    // TMEMLD. It starts at the first tile's C too, but no beat of its burst may
    // overlap a fill, so the tile behind it cannot even DECIDE its fill until
    // the burst's LAST read has passed: F = C + BURST_BEATS. That fill is
    // resident at F + FILL_READS + 1, and a residency-bound start lands exactly
    // there. So the last completion moves to
    // C + BURST_BEATS + FILL_READS + 1 + TMMA_LAT:
    //     TMMA_LAT + BURST_BEATS + FILL_READS + 1 - DIM
    //     = 25 + 2 + 8 + 1 - 16 = 20.
    // Equivalently, and this is the form the sequencer's header derives it in,
    // the lookahead asserts from read index max(FILL_READS - RD_LEAD, 0) and the
    // start is RD_LEAD after that -- the same cycle whenever the clamp is
    // inactive.
    {
        const auto arm = [&](std::optional<OpKind> interposed) -> uint64_t {
            std::vector<Op> ops{make_tmma(0, 0x20, 0x0000, 0x1000, 1, seed)};
            if (interposed.has_value()) {
                ops.push_back(make_move(*interposed, 1, 0x33, 0x0200, 2, seed));
            }
            ops.push_back(make_tmma(2, 0x40, 0x0000, 0x1080,
                                    interposed.has_value() ? 3 : 2, seed));
            const ProbeResult run = probe(ops, 8 * TMMA_LAT, seed);
            if (run.completions.size() != ops.size()) return 0;
            return run.completions.back().first;
        };
        const uint64_t base = arm(std::nullopt);
        const uint64_t with_tmemz = arm(OpKind::TMEMZ);
        const uint64_t with_tmemld = arm(OpKind::TMEMLD);
        if (base == 0 || with_tmemz == 0 || with_tmemld == 0) {
            return fail("move-interleave arms (all ops must retire)",
                        "3 completions per arm", "fewer");
        }
        report.tmemz_bubble = with_tmemz - base;
        report.tmemld_bubble = with_tmemld - base;
        const uint64_t want_tmemz = TMMA_LAT + MOVE_LAT - DIM;
        // The residency-bound start of the tile behind the burst, expressed
        // through the lookahead clamp so it holds at any fill length.
        const uint64_t lead_index =
            FILL_READS > RD_LEAD ? FILL_READS - RD_LEAD : 0;
        const uint64_t want_tmemld =
            TMMA_LAT + BURST_BEATS + lead_index + RD_LEAD + 1 - DIM;
        if (report.tmemz_bubble != want_tmemz) {
            return fail("TMEMZ interleave bubble", std::to_string(want_tmemz),
                        std::to_string(report.tmemz_bubble));
        }
        if (report.tmemld_bubble != want_tmemld) {
            return fail("TMEMLD interleave bubble", std::to_string(want_tmemld),
                        std::to_string(report.tmemld_bubble));
        }
    }

    return report;
}

std::vector<Scenario> build_scenarios(size_t ops) {
    const StallStormConfig no_stall{};
    const StallStormConfig sparse{0.08, 0.30, 1, 2};
    const StallStormConfig dense{0.25, 0.65, 1, 4};
    const StallStormConfig bursty{0.03, 0.85, 5, 12};

    std::vector<Scenario> scenarios;
    const auto add = [&](const char* name, const StallStormConfig& stalls,
                         uint32_t warps, unsigned tmemld, unsigned tmemz,
                         unsigned gap, unsigned repeat_a, unsigned clamp,
                         unsigned tmemrd, const char* directed = "") {
        Scenario scenario;
        scenario.name = name;
        scenario.stalls = stalls;
        scenario.ops = ops;
        scenario.num_warps = warps;
        scenario.tmemld_pct = tmemld;
        scenario.tmemz_pct = tmemz;
        scenario.max_gap = gap;
        scenario.repeat_a_pct = repeat_a;
        scenario.clamp_pct = clamp;
        scenario.tmemrd_pct = tmemrd;
        scenario.directed = directed;
        scenarios.push_back(std::move(scenario));
    };

    // The mutation gate runs one iteration, so the first scenario is the one
    // with everything live at once: every perturbation the harness can apply is
    // observable inside it.
    add("mixed/dense-stall", dense, 4, 15, 20, 3, 50, 15, 60);
    // Arrival storm at the bubble-free cadence: the only schedule in which
    // consecutive drains actually abut, and the one the DIM-cycle cadence and
    // the two-slot prefetch are for.
    add("tmma-storm/no-stall", no_stall, 8, 0, 0, 0, 70, 0, 70);
    // Move-heavy: every op chains on the previous completion, the overwrite
    // port carries the traffic, and the TMEMLD burst / fill non-overlap rule is
    // exercised on nearly every op.
    add("move-heavy/sparse-stall", sparse, 4, 30, 30, 1, 40, 20, 50);
    // Long freeze bursts straddling a fill, a beat run, a drain walk and the
    // parity lookahead at once.
    add("burst-stall/mixed", bursty, 6, 20, 20, 4, 50, 20, 60);
    // Wait-group-shaped: one warp issuing a long uninterrupted run, which is
    // the shape TWAIT imm=N infers retirement from, so per-warp in-order
    // completion is the property under load here.
    add("wait-group/dense-stall", dense, 2, 10, 15, 0, 80, 10, 40);
    // The TMEMLD payload path, on its own. The whole captured workload corpus
    // contains no TMEMLD -- every TMEM_OVW in it is a TMEMZ -- so the L2 replays
    // never route a scratchpad burst return through the cluster's overwrite-data
    // mux. This arm does nothing else: six TMEMLDs at distinct rows, so the
    // readback drain compares each burst's 32 seeded words against the
    // functional oracle with no accumulate or zero traffic able to mask a
    // mis-aligned or mis-selected payload.
    add("tmemld-payload/no-stall", no_stall, 2, 0, 0, 0, 0, 0, 30, "LLLLLL");
    // The minimal composition corner the random arms above also reach: a
    // TMEMLD queued behind a move whose own start is BLOCKED by the TMMA ahead
    // of it. Named and directed so that the divergence it exposes has a
    // one-line identity instead of only a seed -- see the file header's
    // divergence section for its cycle-by-cycle shape.
    add("tmemld-after-blocked-move", no_stall, 1, 0, 0, 0, 0, 0, 0, "MZL");
    return scenarios;
}

}  // namespace

int main(int argc, char** argv) {
    Verilated::commandArgs(argc, argv);

    // Three arguments of this executable's own, stripped before the shared
    // parser sees them.
    bool invert_gate = false;
    std::string only_scenario;
    std::vector<char*> forwarded;
    forwarded.reserve(static_cast<size_t>(argc));
    for (int i = 0; i < argc; ++i) {
        if (std::strcmp(argv[i], "--invert-tmemrd-gate") == 0) {
            invert_gate = true;
            continue;
        }
        if (std::strncmp(argv[i], "--scenario=", 11) == 0) {
            only_scenario = argv[i] + 11;
            continue;
        }
        forwarded.push_back(argv[i]);
    }

    LockstepOptions options;
    try {
        options = parse_lockstep_options(
            static_cast<int>(forwarded.size()), forwarded.data(),
            "lockstep_tensor_cluster: drives constrained-random legal dispatch "
            "streams into rtl/core/tensor_core_cluster.sv and into the sim's "
            "own TensorUnit object, comparing every declared output every "
            "cycle, and measures the cluster's schedule constants at its edges. "
            "Adds --invert-tmemrd-gate (the violating control for the "
            "never-loses-rd_stall invariant, which must fail) and "
            "--scenario=<name>, which runs one named scenario instead of the "
            "whole sweep.");
    } catch (const std::exception& error) {
        std::cerr << "lockstep_tensor_cluster: " << error.what() << "\n";
        return 2;
    }

    // ---- the directed schedule probes ---------------------------------------
    const ProbeReport probes = probe_schedule_invariants(options.seed);
    if (probes.divergence.has_value()) {
        std::cout << "PROBE schedule-invariants\n";
        return report_divergence(*probes.divergence);
    }
    std::cout << "PROBE tensor_cluster tmma_completion_offset="
              << probes.tmma_offset << " cadence=" << probes.cadence
              << " move_completion_offset=" << probes.move_offset
              << " tmemz_interleave_bubble=" << probes.tmemz_bubble
              << " tmemld_interleave_bubble=" << probes.tmemld_bubble << "\n";

    const uint64_t iterations = options.iterations != 0 ? options.iterations : 2;
    std::vector<Scenario> scenarios = build_scenarios(24);
    if (!only_scenario.empty()) {
        std::vector<Scenario> selected;
        for (const Scenario& scenario : scenarios) {
            if (scenario.name == only_scenario) selected.push_back(scenario);
        }
        if (selected.empty()) {
            std::cerr << "lockstep_tensor_cluster: no scenario named '"
                      << only_scenario << "'\n";
            return 2;
        }
        scenarios = std::move(selected);
    }

    ScenarioResult totals;
    bool mutation_fired = false;
    for (uint64_t iteration = 0; iteration < iterations; ++iteration) {
        for (const Scenario& scenario : scenarios) {
            const uint32_t seed =
                options.seed + static_cast<uint32_t>(iteration * 0x9E3779B9u) +
                static_cast<uint32_t>(std::hash<std::string>{}(scenario.name));
            ScenarioResult result;
            try {
                result = run_scenario(scenario, seed, options.mutation,
                                      invert_gate);
            } catch (const std::exception& error) {
                std::cerr << "lockstep_tensor_cluster: scenario "
                          << scenario.name << " seed 0x" << std::hex << seed
                          << std::dec << ": " << error.what() << "\n";
                return 2;
            }
            totals.logical += result.logical;
            totals.real += result.real;
            totals.comparisons += result.comparisons;
            totals.frozen += result.frozen;
            totals.tmma_ops += result.tmma_ops;
            totals.tmemld_ops += result.tmemld_ops;
            totals.tmemz_ops += result.tmemz_ops;
            totals.clamped_ops += result.clamped_ops;
            totals.completions += result.completions;
            totals.parity_live += result.parity_live;
            totals.rd_offered += result.rd_offered;
            totals.rd_admitted += result.rd_admitted;
            totals.rd_deferred += result.rd_deferred;
            totals.rd_stall_hits += result.rd_stall_hits;
            totals.cadence_runs += result.cadence_runs;
            totals.tmem_rows_checked += result.tmem_rows_checked;
            mutation_fired = mutation_fired || result.mutation_fired;
            if (result.divergence.has_value()) {
                std::cout << "SCENARIO " << scenario.name << " seed=0x"
                          << std::hex << seed << std::dec << "\n";
                return report_divergence(*result.divergence);
            }
        }
    }

    if (options.mutation != Mutation::NONE && !mutation_fired) {
        std::cerr << "lockstep_tensor_cluster: --mutate="
                  << mutation_name(options.mutation)
                  << " never found a cycle to perturb; the gate did not run\n";
        return 2;
    }

    // ---- THE STANDING INVARIANT, and its violating control -------------------
    if (invert_gate) {
        // Only colliding candidates were presented. If rd_stall never fired,
        // the invariant above proved nothing: a DUT that tied the wire low
        // would have passed it unconditionally.
        if (totals.rd_stall_hits == 0) {
            std::cerr << "lockstep_tensor_cluster: --invert-tmemrd-gate "
                         "presented " << totals.rd_admitted
                      << " deliberately colliding TMEMRD request(s) and "
                         "rd_stall never fired -- the never-loses invariant is "
                         "vacuous\n";
            return 2;
        }
        std::cout << "CONTROL tensor_cluster inverted-gate colliding_requests="
                  << totals.rd_admitted
                  << " rd_stall_cycles=" << totals.rd_stall_hits << "\n";
        return 0;
    }
    if (totals.rd_stall_hits != 0) {
        return report_divergence(
            {totals.real, totals.logical,
             "rd_stall (gate-obeying TMEMRD traffic must never lose)", "0",
             std::to_string(totals.rd_stall_hits) + " cycle(s)"});
    }

    // ---- the vacuity self-check ---------------------------------------------
    // A sweep that never ran a tile, never moved a row, never reached the
    // clamp, never abutted two drains, never held a live parity slot, never
    // deferred a TMEMRD candidate, never admitted one, never checked a TMEM row
    // and never froze proved nothing about the corners it exists to reach,
    // however many cycles it burned. It applies to the WHOLE sweep: a single
    // named scenario is deliberately narrow and is not required to reach every
    // corner on its own.
    if (options.mutation == Mutation::NONE && only_scenario.empty()) {
        if (totals.tmma_ops == 0 || totals.tmemld_ops == 0 ||
            totals.tmemz_ops == 0 || totals.clamped_ops == 0 ||
            totals.cadence_runs == 0 || totals.parity_live == 0 ||
            totals.rd_admitted == 0 || totals.rd_deferred == 0 ||
            totals.tmem_rows_checked == 0 || totals.frozen == 0) {
            std::cerr << "lockstep_tensor_cluster: the sweep never reached a "
                         "tile (" << totals.tmma_ops << "), a TMEMLD ("
                      << totals.tmemld_ops << "), a TMEMZ ("
                      << totals.tmemz_ops << "), a clamped row ("
                      << totals.clamped_ops << "), an abutting drain pair ("
                      << totals.cadence_runs << "), a live parity slot ("
                      << totals.parity_live << "), an admitted TMEMRD ("
                      << totals.rd_admitted << "), a deferred TMEMRD ("
                      << totals.rd_deferred << "), a TMEM row readback ("
                      << totals.tmem_rows_checked << ") or a frozen cycle ("
                      << totals.frozen << ")\n";
            return 2;
        }
    }

    std::cout << "LOCKSTEP tensor_cluster PASS seed=0x" << std::hex
              << options.seed << std::dec << " iterations=" << iterations
              << " scenarios=" << scenarios.size()
              << " logical_cycles=" << totals.logical
              << " real_cycles=" << totals.real
              << " frozen_cycles=" << totals.frozen
              << " tmma=" << totals.tmma_ops
              << " tmemld=" << totals.tmemld_ops
              << " tmemz=" << totals.tmemz_ops
              << " clamped=" << totals.clamped_ops
              << " completions=" << totals.completions
              << " abutting_drains=" << totals.cadence_runs
              << " parity_status_live=" << totals.parity_live
              << " tmemrd_offered=" << totals.rd_offered
              << " tmemrd_admitted=" << totals.rd_admitted
              << " tmemrd_deferred=" << totals.rd_deferred
              << " rd_stall_cycles=" << totals.rd_stall_hits
              << " tmem_rows_checked=" << totals.tmem_rows_checked
              << " signal_comparisons=" << totals.comparisons << "\n";
    return 0;
}
