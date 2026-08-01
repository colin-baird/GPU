// lockstep_smem_unit — random lockstep cosim for rtl/core/smem_unit.sv (ladder
// rung L3, rtl/CLAUDE.md), plus the directed occupancy probes that pin the
// unit's absolute schedule at its own edges.
//
// REFERENCE: THE SIM'S `SharedMemoryUnit` OBJECT ITSELF, stepped one logical
// cycle at a time through seed_next/evaluate/commit, exactly as TimingModel
// steps it. smem_unit.sv's header derives its schedule from that object rather
// than restating spec §5.7's occupancy, so the object is the only reference
// that can say whether the derivation holds cycle for cycle. What the
// comparison carries is therefore not "the RTL is a legal scratchpad" but "the
// RTL is the timing model's scratchpad", access for access, under stimulus no
// workload produces.
//
// ---------------------------------------------------------------------
// THE THREE PROTOCOL PARTNERS ARE REAL SIM OBJECTS, NOT SYNTHETIC AGENTS
//
// The sim unit's two pop gates are not parameters — they are reads of a
// `TensorUnit`'s and a `CopyEngine`'s published ownership state
// (timing_discipline.md rows 21(a) and 25), and both back-pointers are
// nullptr-tolerant in the sense that a null one NEVER blocks. A harness that
// invented its own grant trains would therefore drive a DUT that blocks against
// a reference that never does, and every ownership window would read as a
// divergence.
//
// So the grant generators here are the real objects, wired exactly as the sim's
// own arbitration fixture wires them (sim/tests/test_copy_write_arbitration.cpp
// `ArbFixture`): CopyEngine -> TensorUnit -> SharedMemoryUnit in the production
// sweep order, each unit reading the scratchpad's committed port-busy state on
// its own side of the handshake, with a FixedLatencyMemory behind the engine so
// its line reads actually return. The harness drives their arrival streams —
// TMMA dispatches and CPASYNC descriptors at scenario-controlled density — and
// wires whatever ownership they publish onto the DUT's `strm_owned_q` /
// `strm_acquire` / `eng_owned_q` / `eng_acquire` pins. Both sides then see one
// grant stream, produced by the implementation that owns the requester half of
// the protocol, rather than two hand-rolled ones that have to be argued equal.
//
// That arrangement is also what makes the ONE-CYCLE ACQUIRE RACE reachable at
// all: the requesters acquire on the first cycle the committed port-busy read
// is false, which is exactly the cycle a queued access of the matching type
// would otherwise pop, and `acquire_races` in the census below counts how often
// the sweep actually landed there.
//
// The read/write ENABLES are the harness's, because the sim models no data:
// `strm_rd_en` is driven at scenario density on cycles the streamer's committed
// grant is held, `eng_wr_en` likewise under the engine's. Both are legal by
// the DUT's own input contract (an enable only under the matching grant), and
// the generator re-checks every one of its own emissions against that contract
// plus the two port-mux exclusivity rules before handing the cycle over.
//
// ---------------------------------------------------------------------
// THE FREEZE AXIS, AND WHY EVERY REAL CYCLE HERE IS A LOGICAL CYCLE
//
// smem_unit is the one unit in this tree with NO `stall` port (its header's
// first section; spec §4.7's exemption bullet, timing_discipline.md rows 16 and
// 20). Its registers tick on every cycle by construction. The harness's logical
// /real split exists to express the opposite property — that a frozen real
// cycle re-presents its inputs, does not step the reference, and leaves every
// registered output UNCHANGED — and that last clause is precisely what this
// unit is exempt from: a freeze must not stop its drain. Configuring the stall
// storm to freeze would therefore assert the negation of the contract under
// test.
//
// The mapping is consequently fixed rather than chosen: the storm is a
// default-constructed one that never freezes, one real cycle IS one logical
// cycle, and the `stall` pin the harness writes lands on a field of the DUT
// adapter below that reaches no logic. FREEZE_SKEW is inapplicable for the same
// reason and is not registered as a gate for this unit; the other three
// mutations are.
//
// What replaces it is the PRODUCER-FREEZE window, which is what a global stall
// actually looks like from inside this unit: the AGU, the streamer and the
// engine all gate their own edges on their own tick enables, so a stalled cycle
// presents no push, no enable and no new arrival — while `wb_take`, a pure-read
// consume, stays legal. Scenarios with `freeze_len != 0` drive exactly that,
// and `frozen_busy_cycles` counts the cycles inside such a window on which the
// unit was mid-access, i.e. the cycles whose drain a stall port would have
// wrongly held.
//
// ---------------------------------------------------------------------
// WHAT IS COMPARED, AND WHERE EACH EXPECTATION COMES FROM
//
//   fifo_full_q / fifo_size_q      <- the cross-stage RegFifo's occupancy
//   busy (the two port predicates ORed) <- current_busy()
//   strm_port_busy_q               <- current_stream_port_busy()
//   eng_wr_port_busy_q             <- current_write_port_busy()
//   wb_valid_q                     <- current_has_result()
//   wb_warp_q / wb_dest_q          <- pending_entry(), qualified by wb_valid_q
//   store_path_quiescent_q         <- FIFO empty && !current_write_port_busy()
//
// Pop timing is not a signal: it is the joint transition of fifo_size_q and
// busy, so a pop one cycle early or late is a divergence on one of those two
// before it is anything else.
//
// THE DATA AXIS IS NOT THE SIM'S. The timing model moves no bytes — its
// writeback values are the functional model's precomputed results — so
// `wb_data_q` and `strm_rd_data_q` are compared against a MIRROR SCRATCHPAD
// maintained here from spec §5.7's documented semantics: a store lane's word is
// its address bits [31:2], an out-of-range lane is dropped on a store and reads
// zero on a load, an inactive lane reads zero, and where several active lanes
// share a word the HIGHEST-indexed one wins (the functional model applies a
// warp's stores in ascending lane order).
//
// READ-DURING-WRITE IS NEVER VALUED. prim_ram_sdp's artifact-4 semantics make a
// bank's read UNDEFINED when a write hits the same row in the same cycle, and
// spec §5.7 grants no ordering between a store and a concurrent read. The
// mirror therefore carries a per-lane / per-bank KNOWN flag, and a word whose
// value is ambiguous for a cycle is zeroed on BOTH sides of that cycle's
// comparison — a per-lane DON'T CARE inside one declared wide signal. What is
// still checked across the corner is that the write LANDED: the mirror applies
// it, and every later read of that word is compared.
//
// The ambiguity windows are derived from the access's own degree (the sim's own
// `bank_conflict_degree`, so no second definition of d exists here): a store
// popped at t writes its words at edges t+1 .. t+d, and a load popped at t
// accepts its bank reads at those same edges. Reads and writes outside those
// windows are exact and are compared.
//
// ---------------------------------------------------------------------
// WHAT THE DIRECTED PROBES ADD
//
// The occupancy is a statement about ABSOLUTE cycle counts, and a lockstep
// against the sim cannot pin one: if both sides were wrong the same way the
// comparison would still pass. probe_schedule_invariants() therefore measures
// the unit's own edges against spec §5.7's constants and nothing else — an
// occupancy of exactly shared_mem_bram_latency_cycles + d, a writeback first
// visible at t+d+2, a store's port freed at t+d+2, and a successor popping on
// the first cycle the port is free — for a hand-picked spread of degrees, with
// the sim confirming each number from its own countdown.
#include "Vsmem_unit.h"
#include "verilated.h"

#include "lockstep_harness.h"
#include "lockstep_storms.h"
#include "lockstep_support.h"

#include "gpu_sim/isa.h"
#include "gpu_sim/stats.h"
#include "gpu_sim/timing/copy_engine.h"
#include "gpu_sim/timing/ldst_unit.h"
#include "gpu_sim/timing/memory_interface.h"
#include "gpu_sim/timing/reg.h"
#include "gpu_sim/timing/shared_memory_unit.h"
#include "gpu_sim/timing/tensor_unit.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <deque>
#include <functional>
#include <iostream>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace rtl_lockstep;

// ---------------------------------------------------------------------------
// Geometry, from spec §5.7 / smem_pkg.sv and the sim's matching config defaults
// ---------------------------------------------------------------------------
constexpr int kLanes = 32;                 // WARP_SIZE
constexpr int kBanks = 32;                 // shared_mem_banks
constexpr int kRows = 256;                 // shared_mem_size_words / banks
constexpr uint32_t kSizeWords = 8192;      // shared_mem_size_words
constexpr int kRowLsb = 7;                 // one bank row spans 128 bytes
constexpr int kFifoDepth = 4;              // shared_mem_fifo_depth
constexpr uint32_t kBramLatency = 1;       // shared_mem_bram_latency_cycles
constexpr int kEntryWords = 66;            // ceil(smem_pkg::FIFO_ENTRY_W / 32)

// The protocol partners' geometry, mirroring the sim's own arbitration fixture.
constexpr uint32_t kTensorArrayDim = 16;
constexpr uint32_t kTensorFifoDepth = 16;
constexpr uint32_t kCopyFifoDepth = 8;
constexpr uint32_t kCopyMaxInflight = 4;
constexpr uint32_t kNumMshrs = 4;
constexpr uint32_t kLineBytes = 128;
constexpr uint32_t kMemLatency = 4;

// Scratchpad byte span the tensor operand bases are drawn from.
constexpr uint32_t kSmemBytes = kSizeWords * 4u;

// ---------------------------------------------------------------------------
// Address-keyed data generator: a word's contents are a pure function of its
// index and a seed, so a mirror mismatch names the word that is wrong rather
// than reporting that "some value differs".
// ---------------------------------------------------------------------------
uint32_t generated_word(uint32_t seed, uint32_t word_index) {
    uint32_t x = word_index * 2654435761u + seed;
    x ^= x >> 15;
    x *= 2246822519u;
    x ^= x >> 13;
    x *= 3266489917u;
    x ^= x >> 16;
    return x;
}

uint32_t bank_of_word(uint32_t word) { return word & (kBanks - 1u); }
bool word_in_range(uint32_t word) { return word < kSizeWords; }

// ---------------------------------------------------------------------------
// One queued warp access (one smem_pkg::smem_fifo_entry_t)
// ---------------------------------------------------------------------------
struct Access {
    bool is_load = true;
    uint32_t warp = 0;
    uint32_t dest = 1;
    uint32_t active_mask = 0xFFFFFFFFu;
    std::array<uint32_t, kLanes> addr{};      // full 32-bit BYTE addresses
    std::array<uint32_t, kLanes> st_data{};

    // spec §5.7's low-two-bit masking, made structural: a lane's word index is
    // its address bits [31:2], so a misaligned address maps to its containing
    // word with no fault.
    uint32_t word(int lane) const { return addr[static_cast<size_t>(lane)] >> 2; }
};

// smem_fifo_entry_t is a packed struct, so its FIRST member occupies the most
// significant bits. Laid out from the least significant end:
//   st_data [1023:0] | lane_addr [2047:1024] | active_mask [2079:2048]
//   is_load [2080] | dest [2085:2081] | warp [2088:2086]
void pack_entry(const Access& a, uint32_t* w) {
    for (int i = 0; i < kLanes; i++) w[i] = a.st_data[static_cast<size_t>(i)];
    for (int i = 0; i < kLanes; i++) {
        w[kLanes + i] = a.addr[static_cast<size_t>(i)];
    }
    for (int i = kLanes * 2 + 2; i < kEntryWords; i++) w[i] = 0;
    w[64] = a.active_mask;
    w[65] = (a.is_load ? 1u : 0u) | ((a.dest & 0x1Fu) << 1) |
            ((a.warp & 0x7u) << 6);
}

// The same access as the sim's cross-stage FIFO record. Only the fields the
// SharedMemoryUnit reads behaviorally are populated; `trace.results` is the
// functional model's precomputed writeback payload, which this cosim compares
// against its own mirror instead (see the header's data-axis note).
gpu_sim::AddrGenFIFOEntry to_sim_entry(const Access& a) {
    gpu_sim::AddrGenFIFOEntry e;
    e.valid = true;
    e.warp_id = a.warp;
    e.dest_reg = static_cast<uint8_t>(a.dest);
    e.is_load = false;
    e.is_store = false;
    e.issue_cycle = 0;
    e.trace.warp_id = a.warp;
    e.trace.pc = 0x100;
    e.trace.is_shared_load = a.is_load;
    e.trace.is_shared_store = !a.is_load;
    e.trace.mem_addresses = a.addr;
    e.trace.active_mask = a.active_mask;
    e.trace.decoded.rd = static_cast<uint8_t>(a.dest);
    e.trace.decoded.has_rd = a.is_load;
    for (int i = 0; i < kLanes; i++) {
        e.trace.results[static_cast<size_t>(i)] = 0;
        e.trace.mem_size[static_cast<size_t>(i)] = 4;
    }
    return e;
}

uint32_t degree_of(const Access& a) {
    return gpu_sim::bank_conflict_degree(a.addr, kBanks, a.active_mask);
}

// ---------------------------------------------------------------------------
// The DUT adapter
//
// The harness owns three pins on every unit it drives: clk, rst_n and the
// combinational `stall` freeze. smem_unit has the first two and, structurally,
// not the third (its header's exemption section). The adapter supplies a
// `stall` field that reaches no logic; the storm below never freezes, so it
// only ever carries 0, and the adapter is what makes that fact local and
// visible instead of a silent template mismatch.
// ---------------------------------------------------------------------------
struct SmemDut {
    Vsmem_unit core;
    uint8_t clk = 0;
    uint8_t rst_n = 0;
    uint8_t stall = 0;   // not a port on this unit — see above

    void eval() {
        core.clk = clk;
        core.rst_n = rst_n;
        core.eval();
    }
};

// ---------------------------------------------------------------------------
// The reference side: the sim's SharedMemoryUnit and its two protocol partners
//
// Split into begin()/end() at exactly the point the harness splits: begin()
// runs everything upstream of the scratchpad in the production sweep order, so
// the two COMBINATIONAL backward acquire wires are driven and readable when the
// stimulus assembles the cycle's input vector; end() runs the scratchpad itself
// and every commit, so the expectations that follow are read from committed
// state.
// ---------------------------------------------------------------------------
class SimEnv {
public:
    SimEnv()
        : mem_(kMemLatency, stats_),
          smem_(kBanks, kBramLatency, stats_, /*dual_port=*/true),
          tensor_(kTensorArrayDim, kTensorFifoDepth, stats_, kBanks),
          engine_(kCopyFifoDepth, kCopyMaxInflight, kNumMshrs, kLineBytes,
                  kBanks, stats_, /*dual_port=*/true) {
        mem_.set_response_queues(&responses_, &write_acks_);
        smem_.set_shared_mem_fifo(&smem_fifo_);
        smem_.set_tensor_unit(&tensor_);
        smem_.set_copy_engine(&engine_);
        tensor_.set_shared_memory_unit(&smem_);
        engine_.set_memory_interface(&mem_);
        engine_.set_shared_memory_unit(&smem_);
        engine_.set_tensor_unit(&tensor_);
    }

    const gpu_sim::Stats& stats() const { return stats_; }

    // ---- committed reads, valid DURING the cycle (before begin()) ----------
    bool busy() const { return smem_.current_busy(); }
    bool stream_port_busy() const { return smem_.current_stream_port_busy(); }
    bool write_port_busy() const { return smem_.current_write_port_busy(); }
    bool has_result() const { return smem_.current_has_result(); }
    size_t fifo_size() const { return smem_fifo_.current_size(); }
    bool fifo_empty() const { return smem_fifo_.current_empty(); }
    uint32_t tensor_fifo_size() const { return tensor_.current_fifo_size(); }
    uint32_t copy_fifo_size() const { return engine_.current_fifo_size(); }
    const gpu_sim::AddrGenFIFOEntry* pending() const {
        return smem_.pending_entry();
    }

    // ---- first half of the cycle ------------------------------------------
    void begin(bool wb_take, const gpu_sim::AddrGenFIFOEntry* push,
               const gpu_sim::DispatchInput* tmma,
               const gpu_sim::DispatchInput* copy, uint64_t cycle) {
        engine_.seed_next();
        tensor_.seed_next();
        smem_.seed_next();
        mem_.evaluate_fabric();
        // The writeback arbiter is sweep position #1 and consume_result() is a
        // pure read of the committed buffer; the release it stages lands at
        // this unit's (ungated) commit.
        if (wb_take) (void)smem_.consume_result();
        if (push != nullptr) smem_fifo_.stage_push(*push);
        if (copy != nullptr) engine_.accept(*copy, cycle);
        engine_.evaluate();
        if (tmma != nullptr) tensor_.accept(*tmma, cycle);
        tensor_.evaluate();
    }

    // ---- the ownership wires, valid between begin() and end() -------------
    bool strm_owned() const { return tensor_.current_smem_owned(); }
    bool strm_acquire() const { return tensor_.next_smem_acquire(); }
    bool eng_owned() const { return engine_.current_smem_write_owned(); }
    bool eng_acquire() const { return engine_.next_smem_write_acquire(); }

    // ---- second half of the cycle -----------------------------------------
    void end() {
        smem_.evaluate();
        engine_.commit();
        tensor_.commit();
        smem_.commit();
        mem_.commit();
        // The ungated cross-stage FIFO commit pass.
        smem_fifo_.commit();
        responses_.commit();
        write_acks_.commit();
    }

private:
    gpu_sim::Stats stats_;
    gpu_sim::RegFifo<gpu_sim::MemoryResponse> responses_;
    gpu_sim::RegFifo<gpu_sim::MemoryResponse> write_acks_;
    gpu_sim::RegFifo<gpu_sim::AddrGenFIFOEntry> smem_fifo_;
    gpu_sim::FixedLatencyMemory mem_;
    gpu_sim::SharedMemoryUnit smem_;
    gpu_sim::TensorUnit tensor_;
    gpu_sim::CopyEngine engine_;
};

// ---------------------------------------------------------------------------
// Stimulus
// ---------------------------------------------------------------------------
struct Inputs {
    bool push = false;
    Access entry{};

    bool wb_take = false;

    bool strm_rd_en = false;
    uint32_t strm_row = 0;
    bool strm_owned = false;
    bool strm_acquire = false;

    bool eng_wr_en = false;
    uint32_t eng_row = 0;
    uint32_t eng_wr_mask = 0;
    std::array<uint32_t, kBanks> eng_wr_data{};
    bool eng_owned = false;
    bool eng_acquire = false;
};

void drive_smem(SmemDut& dut, const Inputs& in) {
    dut.core.fifo_push = in.push ? 1 : 0;
    uint32_t entry[kEntryWords];
    pack_entry(in.entry, entry);
    for (int i = 0; i < kEntryWords; i++) dut.core.fifo_entry[i] = entry[i];
    dut.core.wb_take = in.wb_take ? 1 : 0;
    dut.core.strm_rd_en = in.strm_rd_en ? 1 : 0;
    dut.core.strm_rd_addr =
        static_cast<uint16_t>((in.strm_row << kRowLsb) & 0x7FFFu);
    dut.core.strm_owned_q = in.strm_owned ? 1 : 0;
    dut.core.strm_acquire = in.strm_acquire ? 1 : 0;
    dut.core.eng_wr_en = in.eng_wr_en ? 1 : 0;
    dut.core.eng_wr_addr =
        static_cast<uint16_t>((in.eng_row << kRowLsb) & 0x7FFFu);
    dut.core.eng_wr_mask = in.eng_wr_mask;
    for (int b = 0; b < kBanks; b++) {
        dut.core.eng_wr_data[b] = in.eng_wr_data[static_cast<size_t>(b)];
    }
    dut.core.eng_owned_q = in.eng_owned ? 1 : 0;
    dut.core.eng_acquire = in.eng_acquire ? 1 : 0;
}

// ---------------------------------------------------------------------------
// The address regimes spec §5.7 distinguishes. Each scenario weights them.
// ---------------------------------------------------------------------------
enum class Regime {
    STRIDE1,        // consecutive words -> consecutive banks: conflict-free
    BROADCAST,      // every lane on one word: merged into one access
    ONE_BANK,       // stride-BANKS distinct words: the WARP_SIZE-way worst case
    SAME_BANK_K,    // k distinct words on one bank: degree exactly k
    SCATTERED,      // random in-range
    GROUPED,        // groups of four sharing a word: partial broadcast
    OOB_MIXED,      // mostly in-range with deliberate out-of-range lanes
    FULL_RANGE      // full 30-bit words: out-of-range lanes appear naturally
};
constexpr int kRegimes = 8;

Regime pick_regime(const std::array<double, kRegimes>& weights,
                   std::mt19937& rng) {
    double total = 0.0;
    for (double w : weights) total += w;
    std::uniform_real_distribution<double> unif(0.0, total);
    double draw = unif(rng);
    for (int i = 0; i < kRegimes; i++) {
        draw -= weights[static_cast<size_t>(i)];
        if (draw <= 0.0) return static_cast<Regime>(i);
    }
    return Regime::SCATTERED;
}

// A random legal access. §2.6 guarantees a non-zero active mask for any
// executing instruction, so the generator never emits one — that is the unit's
// unguarded input contract, and an emitted zero mask would leave the residual
// empty and the occupancy unbounded.
Access make_access(const std::array<double, kRegimes>& weights,
                   double load_share, double x0_share, double misalign_share,
                   double single_lane_share, uint32_t data_seed,
                   std::mt19937& rng) {
    std::uniform_real_distribution<double> unif(0.0, 1.0);
    std::uniform_int_distribution<uint32_t> any32(0u, 0xFFFFFFFFu);

    Access a;
    a.is_load = unif(rng) < load_share;
    a.warp = std::uniform_int_distribution<uint32_t>(0, 7)(rng);
    a.dest = a.is_load ? std::uniform_int_distribution<uint32_t>(1, 31)(rng) : 0u;
    if (a.is_load && unif(rng) < x0_share) a.dest = 0u;

    if (unif(rng) < single_lane_share) {
        a.active_mask = 1u << std::uniform_int_distribution<uint32_t>(0, 31)(rng);
    } else if (unif(rng) < 0.35) {
        a.active_mask = any32(rng);
        if (a.active_mask == 0u) a.active_mask = 1u;
    } else {
        a.active_mask = 0xFFFFFFFFu;
    }

    const Regime regime = pick_regime(weights, rng);
    const uint32_t base =
        std::uniform_int_distribution<uint32_t>(0, kSizeWords - 1)(rng);
    const uint32_t bank = std::uniform_int_distribution<uint32_t>(0, 31)(rng);
    const uint32_t k = std::uniform_int_distribution<uint32_t>(2, 16)(rng);

    for (int i = 0; i < kLanes; i++) {
        const uint32_t lane = static_cast<uint32_t>(i);
        uint32_t w = 0;
        switch (regime) {
            case Regime::STRIDE1:
                w = (base + lane) % kSizeWords;
                break;
            case Regime::BROADCAST:
                w = base;
                break;
            case Regime::ONE_BANK:
                w = ((lane * kBanks) % kSizeWords) + bank;
                break;
            case Regime::SAME_BANK_K:
                w = (((lane % k) * kBanks) % kSizeWords) + bank;
                break;
            case Regime::SCATTERED:
                w = std::uniform_int_distribution<uint32_t>(
                    0, kSizeWords - 1)(rng);
                break;
            case Regime::GROUPED:
                w = (base + lane / 4u) % kSizeWords;
                break;
            case Regime::OOB_MIXED:
                w = (unif(rng) < 0.25)
                        ? kSizeWords + std::uniform_int_distribution<uint32_t>(
                                           0, 1023)(rng)
                        : (base + lane) % kSizeWords;
                break;
            default:
                w = any32(rng) >> 2;
                break;
        }
        uint32_t addr = w << 2;
        if (unif(rng) < misalign_share) addr |= (any32(rng) & 3u);
        a.addr[static_cast<size_t>(i)] = addr;
        a.st_data[static_cast<size_t>(i)] =
            generated_word(data_seed, w) ^ (lane * 0x9E3779B9u);
    }
    return a;
}

// ---------------------------------------------------------------------------
// The mirror scratchpad and its per-word ambiguity bookkeeping
// ---------------------------------------------------------------------------
struct Flight {
    bool active = false;
    bool is_load = false;
    uint32_t degree = 0;
    uint64_t pop_cycle = 0;
    Access access{};
    // A load's per-lane expectation, snapshotted at the pop and invalidated by
    // any engine write that lands inside the bank-read window.
    std::array<uint32_t, kLanes> expect{};
    std::array<bool, kLanes> known{};
    // A store's written words, ambiguous to a concurrent read for the length
    // of its own write window.
    std::vector<uint32_t> written;

    bool in_bank_window(uint64_t cycle) const {
        return active && cycle >= pop_cycle + 1 &&
               cycle <= pop_cycle + degree;
    }
};

// ---------------------------------------------------------------------------
// Scenario definition
// ---------------------------------------------------------------------------
struct Scenario {
    std::string name;
    size_t accesses = 80;
    double push_density = 0.5;
    double load_share = 0.5;
    double x0_share = 0.04;
    double misalign_share = 0.10;
    double single_lane_share = 0.08;
    // Arrival densities for the two real protocol partners.
    double tensor_density = 0.0;
    double copy_density = 0.0;
    // Per-cycle enable density while the matching grant is committed.
    double strm_read_density = 0.6;
    double eng_write_density = 0.6;
    // Writeback-arbiter withholding: a geometric short hold, with a share of
    // deliberately long ones (30..70 cycles) so the loser-holds path is
    // exercised well past any drain length.
    double take_density = 0.5;
    double long_hold_share = 0.04;
    // Producer-freeze windows (see the header): `freeze_len` cycles out of
    // every `freeze_period`, at a random phase.
    uint32_t freeze_period = 0;
    uint32_t freeze_len = 0;
    std::array<double, kRegimes> regimes{};
};

struct ScenarioResult {
    std::optional<Divergence> divergence;
    uint64_t logical = 0;
    uint64_t real = 0;
    uint64_t comparisons = 0;
    uint64_t pushed = 0;
    uint64_t retired = 0;
    uint64_t loads = 0;
    uint64_t stores = 0;
    uint64_t x0_loads = 0;
    uint64_t conflicts = 0;         // degree > 1
    uint64_t worst_case = 0;        // degree == 32
    uint64_t oob_lanes = 0;
    uint64_t misaligned_lanes = 0;
    uint64_t fifo_full_cycles = 0;
    uint64_t wb_hold_cycles = 0;
    uint64_t long_holds = 0;
    uint64_t blocked_load_pops = 0;
    uint64_t blocked_store_pops = 0;
    uint64_t acquire_races = 0;
    uint64_t strm_reads = 0;
    uint64_t eng_writes = 0;
    uint64_t store_during_stream = 0;
    uint64_t load_during_eng_write = 0;
    uint64_t rdw_corners = 0;
    uint64_t frozen_cycles = 0;
    uint64_t frozen_busy_cycles = 0;
    uint64_t wb_lane_compares = 0;
    uint64_t strm_bank_compares = 0;
    bool mutation_fired = false;
};

// Fill the scratchpad with address-keyed words before the lockstep starts.
//
// The reference side models no storage at all, so seeding is a DUT-plus-mirror
// operation with no counterpart to keep in step. It is safe to run outside the
// harness's cycle loop because an engine row write touches only the bank array:
// with no entry queued there is no pop to fire, so every register the lockstep
// compares is still at its reset value when the first logical cycle begins.
void seed_scratchpad(SmemDut& dut, uint32_t seed, std::vector<uint32_t>& mem) {
    dut.core.eng_owned_q = 1;
    dut.core.eng_wr_en = 1;
    dut.core.eng_wr_mask = 0xFFFFFFFFu;
    for (uint32_t row = 0; row < static_cast<uint32_t>(kRows); row++) {
        dut.core.eng_wr_addr = static_cast<uint16_t>(row << kRowLsb);
        for (int b = 0; b < kBanks; b++) {
            const uint32_t w = row * kBanks + static_cast<uint32_t>(b);
            const uint32_t value = generated_word(seed, w);
            dut.core.eng_wr_data[b] = value;
            mem[w] = value;
        }
        dut.clk = 0;
        dut.eval();
        dut.clk = 1;
        dut.eval();
    }
    dut.core.eng_wr_en = 0;
    dut.core.eng_owned_q = 0;
    dut.core.eng_wr_mask = 0;
    dut.clk = 0;
    dut.eval();
    dut.clk = 1;
    dut.eval();
}

ScenarioResult run_scenario(const Scenario& scenario, uint32_t seed,
                            Mutation mutation) {
    using Harness = LockstepHarness<SmemDut, Inputs>;

    ScenarioResult result;
    SimEnv env;
    // The stall storm is a default-constructed one: it never freezes, which is
    // the only mapping this unit's missing `stall` port admits (see header).
    StallStorm stalls;

    std::vector<uint32_t> mem(kSizeWords, 0u);
    Flight flight;
    flight.known.fill(true);

    // The harness-side shadow of the cross-stage FIFO, in the same order, so a
    // pop can be attributed to the entry it consumed.
    std::deque<Access> shadow;

    std::array<uint32_t, kBanks> strm_expect{};
    std::array<bool, kBanks> strm_known{};
    strm_expect.fill(0u);
    strm_known.fill(true);

    // Written by reference() and read by sample_registered() in the same cycle:
    // the per-lane / per-bank KNOWN masks that make an ambiguous word a
    // don't-care on both sides at once.
    std::array<bool, kLanes> wb_known_now{};
    std::array<bool, kBanks> strm_known_now{};
    wb_known_now.fill(false);
    strm_known_now.fill(false);

    std::mt19937 agent_rng(seed ^ 0x5A1E37u);
    uint64_t logical_now = 0;
    bool pre_busy = false;
    size_t pushed = 0;
    uint32_t hold_remaining = 0;
    bool hold_armed = false;
    const uint32_t freeze_phase =
        scenario.freeze_period == 0
            ? 0u
            : std::uniform_int_distribution<uint32_t>(
                  0, scenario.freeze_period - 1)(agent_rng);
    bool run_complete = false;

    Harness::Config config;
    // smem_unit publishes no combinational output: its three port predicates
    // are zero-logic functions of committed registers (its header's
    // "Committed-state outputs" section), so they carry the REGISTERED
    // classification and are compared as what the flops hold after the edge.
    config.registered_names = {"fifo_full_q",        "fifo_size_q",
                               "busy",               "strm_port_busy_q",
                               "eng_wr_port_busy_q", "store_path_quiescent_q",
                               "wb_valid_q",         "wb_warp_q",
                               "wb_dest_q",          "wb_data_q",
                               "strm_rd_data_q"};
    config.seed = seed;
    config.mutation = mutation;

    Harness::Callbacks callbacks;

    callbacks.stimulus = [&](std::mt19937& rng, uint64_t logical) -> Inputs {
        std::uniform_real_distribution<double> unif(0.0, 1.0);
        logical_now = logical;
        Inputs in;

        // ---- committed reads, as a producer sees them DURING this cycle ----
        pre_busy = env.busy();
        const bool have_result = env.has_result();
        const size_t queued = env.fifo_size();
        const bool frozen =
            scenario.freeze_period != 0 &&
            ((logical + freeze_phase) % scenario.freeze_period) <
                scenario.freeze_len;
        if (frozen) {
            result.frozen_cycles++;
            if (pre_busy) result.frozen_busy_cycles++;
        }
        if (queued == static_cast<size_t>(kFifoDepth)) result.fifo_full_cycles++;

        // ---- the writeback arbiter agent -----------------------------------
        // A pure-read consume, legal on any cycle including a frozen one: the
        // unit's only hold is loser-holds against the global gather buffer.
        if (have_result) {
            if (!hold_armed) {
                hold_armed = true;
                hold_remaining =
                    unif(rng) < scenario.long_hold_share
                        ? std::uniform_int_distribution<uint32_t>(30, 70)(rng)
                        : 0u;
                if (hold_remaining >= 30) result.long_holds++;
            }
            // Once every generated access has been pushed the arbiter stops
            // withholding, so the run drains inside its budget however sparse
            // the scenario's take density is.
            const bool draining = pushed == scenario.accesses;
            if (hold_remaining > 0 && !draining) {
                hold_remaining--;
                result.wb_hold_cycles++;
            } else if (draining || unif(rng) < scenario.take_density) {
                in.wb_take = true;
                hold_armed = false;
            } else {
                result.wb_hold_cycles++;
            }
        } else {
            hold_armed = false;
        }

        // ---- the SIMT push agent -------------------------------------------
        // The scheduler's occupancy gate makes a push while full structurally
        // impossible (the fifo_reg contract, carried up unguarded), so the
        // generator enforces it rather than the DUT.
        if (!frozen && pushed < scenario.accesses &&
            queued < static_cast<size_t>(kFifoDepth) &&
            unif(rng) < scenario.push_density) {
            in.push = true;
            in.entry = make_access(scenario.regimes, scenario.load_share,
                                   scenario.x0_share, scenario.misalign_share,
                                   scenario.single_lane_share, seed, rng);
            pushed++;
        }

        // ---- the two protocol partners' arrival streams --------------------
        gpu_sim::DispatchInput tmma;
        gpu_sim::DispatchInput copy;
        bool have_tmma = false;
        bool have_copy = false;
        if (!frozen && !run_complete &&
            env.tensor_fifo_size() + 1 < kTensorFifoDepth &&
            unif(rng) < scenario.tensor_density) {
            tmma.decoded.type = gpu_sim::InstructionType::TMMA;
            tmma.decoded.target_unit = gpu_sim::ExecUnit::TENSOR;
            tmma.warp_id = std::uniform_int_distribution<uint32_t>(0, 3)(rng);
            const uint32_t max_row = (kSmemBytes - 256u) / 128u;
            tmma.trace.tensor_a_base =
                128u * std::uniform_int_distribution<uint32_t>(0, max_row)(rng);
            tmma.trace.tensor_b_base =
                128u * std::uniform_int_distribution<uint32_t>(0, max_row)(rng);
            tmma.trace.tensor_row =
                16u * std::uniform_int_distribution<uint32_t>(0, 15)(rng);
            have_tmma = true;
        }
        if (!frozen && !run_complete &&
            env.copy_fifo_size() + 1 < kCopyFifoDepth &&
            unif(rng) < scenario.copy_density) {
            const uint32_t rows =
                std::uniform_int_distribution<uint32_t>(1, 4)(rng);
            const uint32_t row_bytes = 128u;
            copy.decoded.type = gpu_sim::InstructionType::COPY_ASYNC;
            copy.decoded.target_unit = gpu_sim::ExecUnit::COPY;
            copy.warp_id = std::uniform_int_distribution<uint32_t>(0, 3)(rng);
            copy.trace.copy_src_base =
                128u * std::uniform_int_distribution<uint32_t>(0, 255)(rng);
            copy.trace.copy_dest_base = 0;
            copy.trace.copy_row_stride = row_bytes;
            copy.trace.copy_shape_packed =
                (gpu_sim::isa::COPY_MODE_LINEAR
                 << gpu_sim::isa::COPY_SHAPE_MODE_SHIFT) |
                (rows << gpu_sim::isa::COPY_SHAPE_ROWS_SHIFT) |
                (row_bytes << gpu_sim::isa::COPY_SHAPE_ROW_BYTES_SHIFT);
            have_copy = true;
        }

        // ---- step everything upstream of the scratchpad --------------------
        const gpu_sim::AddrGenFIFOEntry sim_entry =
            in.push ? to_sim_entry(in.entry) : gpu_sim::AddrGenFIFOEntry{};
        env.begin(in.wb_take, in.push ? &sim_entry : nullptr,
                  have_tmma ? &tmma : nullptr, have_copy ? &copy : nullptr,
                  logical);
        if (in.push) shadow.push_back(in.entry);

        // ---- the ownership wires, now driven ------------------------------
        in.strm_owned = env.strm_owned();
        in.strm_acquire = env.strm_acquire();
        in.eng_owned = env.eng_owned();
        in.eng_acquire = env.eng_acquire();

        // ---- the two address-port enables, under their grants --------------
        const bool load_draining = flight.in_bank_window(logical) &&
                                   flight.is_load;
        const bool store_draining = flight.in_bank_window(logical) &&
                                    !flight.is_load;
        if (!frozen && in.strm_owned && !load_draining &&
            unif(rng) < scenario.strm_read_density) {
            in.strm_rd_en = true;
            in.strm_row = std::uniform_int_distribution<uint32_t>(
                0, static_cast<uint32_t>(kRows) - 1)(rng);
            result.strm_reads++;
            if (store_draining) result.store_during_stream++;
        }
        if (!frozen && in.eng_owned && !store_draining &&
            unif(rng) < scenario.eng_write_density) {
            in.eng_wr_en = true;
            in.eng_row = std::uniform_int_distribution<uint32_t>(
                0, static_cast<uint32_t>(kRows) - 1)(rng);
            in.eng_wr_mask =
                std::uniform_int_distribution<uint32_t>(1u, 0xFFFFFFFFu)(rng);
            for (int b = 0; b < kBanks; b++) {
                in.eng_wr_data[static_cast<size_t>(b)] =
                    std::uniform_int_distribution<uint32_t>(
                        0u, 0xFFFFFFFFu)(rng);
            }
            result.eng_writes++;
            if (load_draining) result.load_during_eng_write++;
        }

        // ---- the pop-gate census -------------------------------------------
        if (!pre_busy && !shadow.empty()) {
            const bool head_load = shadow.front().is_load;
            const bool owned = head_load ? in.strm_owned : in.eng_owned;
            const bool acquiring = head_load ? in.strm_acquire : in.eng_acquire;
            if (owned || acquiring) {
                if (head_load) {
                    result.blocked_load_pops++;
                } else {
                    result.blocked_store_pops++;
                }
                if (acquiring && !owned) result.acquire_races++;
            }
        }

        // ---- the generator re-checks its own legality ----------------------
        // Every clause is one of the unit's unguarded input contracts (its
        // header's INPUT CONTRACTS list) or one of the two port-mux
        // exclusivity rules the 2:1 selects assume. A generator that could
        // emit one of these would produce arguments about whose fault a
        // failure was rather than bug reports.
        if (in.push && queued >= static_cast<size_t>(kFifoDepth)) {
            throw std::logic_error("stimulus pushed while the FIFO was full");
        }
        if (in.push && in.entry.active_mask == 0u) {
            throw std::logic_error("stimulus pushed a zero active mask");
        }
        if (in.wb_take && !have_result) {
            throw std::logic_error("stimulus took an absent result");
        }
        if (in.strm_acquire && env.stream_port_busy()) {
            throw std::logic_error("stimulus acquired a busy read port");
        }
        if (in.eng_acquire && env.write_port_busy()) {
            throw std::logic_error("stimulus acquired a busy write port");
        }
        if (in.strm_rd_en && !in.strm_owned) {
            throw std::logic_error("stimulus read outside the stream grant");
        }
        if (in.eng_wr_en && !in.eng_owned) {
            throw std::logic_error("stimulus wrote outside the engine grant");
        }
        if (in.strm_rd_en && load_draining) {
            throw std::logic_error("stimulus read while a SHLD drained");
        }
        if (in.eng_wr_en && store_draining) {
            throw std::logic_error("stimulus wrote while a SHST drained");
        }
        return in;
    };

    callbacks.drive = drive_smem;

    callbacks.reference = [&](const Inputs& in, Sample& comb, Sample& expect) {
        (void)comb;
        const uint64_t cycle = logical_now;

        // ---- the streamer's read, valued BEFORE this cycle's writes land ---
        // A read accepted at this edge sees every write accepted at an EARLIER
        // one; a write at the same edge on the same bank and row makes that
        // bank's word undefined (prim_ram_sdp artifact 4).
        if (in.strm_rd_en) {
            bool corner = false;
            for (int b = 0; b < kBanks; b++) {
                const uint32_t w =
                    in.strm_row * kBanks + static_cast<uint32_t>(b);
                bool known = true;
                if (in.eng_wr_en && ((in.eng_wr_mask >> b) & 1u) != 0u &&
                    in.eng_row == in.strm_row) {
                    known = false;
                    corner = true;
                }
                if (flight.in_bank_window(cycle) && !flight.is_load &&
                    std::find(flight.written.begin(), flight.written.end(), w) !=
                        flight.written.end()) {
                    known = false;
                    corner = true;
                }
                strm_expect[static_cast<size_t>(b)] = mem[w];
                strm_known[static_cast<size_t>(b)] = known;
            }
            if (corner) result.rdw_corners++;
        } else if (flight.in_bank_window(cycle) && flight.is_load) {
            // A SHLD drain step drives the same bank read ports, so whatever
            // the streamer last latched is overwritten on the banks it elected.
            // Which ones those are is the drain cell's business, not this
            // comparison's: the whole bus is withdrawn until the next streamer
            // read re-establishes it.
            strm_known.fill(false);
        }

        // ---- the engine's write lands --------------------------------------
        if (in.eng_wr_en) {
            for (int b = 0; b < kBanks; b++) {
                if (((in.eng_wr_mask >> b) & 1u) == 0u) continue;
                const uint32_t w =
                    in.eng_row * kBanks + static_cast<uint32_t>(b);
                mem[w] = in.eng_wr_data[static_cast<size_t>(b)];
                // A load capturing this cycle may or may not have read the old
                // word; §5.7 promises no ordering, so the lane is withdrawn.
                if (flight.in_bank_window(cycle) && flight.is_load) {
                    for (int i = 0; i < kLanes; i++) {
                        if (((flight.access.active_mask >> i) & 1u) == 0u) {
                            continue;
                        }
                        if (flight.access.word(i) == w) {
                            flight.known[static_cast<size_t>(i)] = false;
                            result.rdw_corners++;
                        }
                    }
                }
            }
        }

        // ---- step the scratchpad and commit everything ---------------------
        env.end();

        // ---- attribute a pop, and open its ambiguity window ----------------
        if (!pre_busy && env.busy()) {
            if (shadow.empty()) {
                throw std::logic_error(
                    "the reference popped an entry the shadow queue never saw");
            }
            flight = Flight{};
            flight.active = true;
            flight.access = shadow.front();
            shadow.pop_front();
            flight.is_load = flight.access.is_load;
            flight.degree = degree_of(flight.access);
            flight.pop_cycle = cycle;
            flight.known.fill(true);

            if (flight.degree > 1u) result.conflicts++;
            if (flight.degree == 32u) result.worst_case++;
            if (flight.is_load) {
                result.loads++;
                if (flight.access.dest == 0u) result.x0_loads++;
            } else {
                result.stores++;
            }
            for (int i = 0; i < kLanes; i++) {
                if (((flight.access.active_mask >> i) & 1u) == 0u) continue;
                if (!word_in_range(flight.access.word(i))) result.oob_lanes++;
                if ((flight.access.addr[static_cast<size_t>(i)] & 3u) != 0u) {
                    result.misaligned_lanes++;
                }
            }

            if (flight.is_load) {
                // The pop clears all 32 result slots, so an INACTIVE lane reads
                // zero rather than the previous access's value; an
                // out-of-range lane performs no bank access and reads zero
                // (spec §5.7's no-fault path).
                flight.expect.fill(0u);
                for (int i = 0; i < kLanes; i++) {
                    if (((flight.access.active_mask >> i) & 1u) == 0u) continue;
                    const uint32_t w = flight.access.word(i);
                    if (!word_in_range(w)) continue;
                    flight.expect[static_cast<size_t>(i)] = mem[w];
                }
            } else {
                // Every lane merged onto a word addresses one location and
                // only their data differs; the functional model applies a
                // warp's stores in ASCENDING lane order, so the ascending
                // sweep leaves the HIGHEST-indexed merged lane's data standing.
                for (int i = 0; i < kLanes; i++) {
                    if (((flight.access.active_mask >> i) & 1u) == 0u) continue;
                    const uint32_t w = flight.access.word(i);
                    if (!word_in_range(w)) continue;   // dropped, no fault
                    mem[w] = flight.access.st_data[static_cast<size_t>(i)];
                    if (std::find(flight.written.begin(), flight.written.end(),
                                  w) == flight.written.end()) {
                        flight.written.push_back(w);
                    }
                }
            }
        }
        if (flight.active && !env.busy()) {
            flight.active = false;
            result.retired++;
        }

        // ---- the registered group, as held AFTER this cycle's edge ---------
        const size_t queued = env.fifo_size();
        if (queued != shadow.size()) {
            throw std::logic_error(
                "the shadow queue and the reference FIFO disagree on occupancy");
        }
        expect[0] = SignalValue::flag(queued ==
                                      static_cast<size_t>(kFifoDepth));
        expect[1] = SignalValue::scalar(static_cast<uint64_t>(queued));
        expect[2] = SignalValue::flag(env.busy());
        expect[3] = SignalValue::flag(env.stream_port_busy());
        expect[4] = SignalValue::flag(env.write_port_busy());
        expect[5] = SignalValue::flag(env.fifo_empty() && !env.write_port_busy());

        const bool valid = env.has_result();
        expect[6] = SignalValue::flag(valid);
        const gpu_sim::AddrGenFIFOEntry* pending = env.pending();
        if (valid && pending == nullptr) {
            throw std::logic_error(
                "the reference holds a result with no pending entry");
        }
        expect[7] = valid ? SignalValue::scalar(pending->warp_id)
                          : SignalValue::dont_care();
        expect[8] = valid ? SignalValue::scalar(pending->dest_reg)
                          : SignalValue::dont_care();

        // wb_data_q / strm_rd_data_q carry a per-element KNOWN mask: an element
        // whose value the spec leaves undefined this cycle is zeroed on both
        // sides, which is a per-element DON'T CARE inside one declared signal.
        if (valid && !flight.active) {
            throw std::logic_error(
                "a result is held with no access in flight -- the harness lost "
                "track of the access whose lanes it is about to value");
        }
        if (valid) {
            std::array<uint32_t, kLanes> masked{};
            for (int i = 0; i < kLanes; i++) {
                const bool known = flight.known[static_cast<size_t>(i)];
                wb_known_now[static_cast<size_t>(i)] = known;
                masked[static_cast<size_t>(i)] =
                    known ? flight.expect[static_cast<size_t>(i)] : 0u;
                if (known) result.wb_lane_compares++;
            }
            expect[9] = SignalValue::words32(masked.data(), kLanes);
        } else {
            wb_known_now.fill(false);
            expect[9] = SignalValue::dont_care();
        }

        std::array<uint32_t, kBanks> strm_masked{};
        for (int b = 0; b < kBanks; b++) {
            const bool known = strm_known[static_cast<size_t>(b)];
            strm_known_now[static_cast<size_t>(b)] = known;
            strm_masked[static_cast<size_t>(b)] =
                known ? strm_expect[static_cast<size_t>(b)] : 0u;
            if (known) result.strm_bank_compares++;
        }
        expect[10] = SignalValue::words32(strm_masked.data(), kBanks);

        // The scenario is done once every generated access has been pushed and
        // retired and nothing is queued; the loop stops there rather than
        // burning the whole budget on idle cycles.
        run_complete = pushed == scenario.accesses && shadow.empty() &&
                       !env.busy() && !env.has_result();
    };

    callbacks.sample_registered = [&](const SmemDut& dut, Sample& got) {
        const bool strm_busy = dut.core.strm_port_busy_q != 0;
        const bool eng_busy = dut.core.eng_wr_port_busy_q != 0;
        const bool valid = dut.core.wb_valid_q != 0;
        got[0] = SignalValue::flag(dut.core.fifo_full_q != 0);
        got[1] = SignalValue::scalar(dut.core.fifo_size_q);
        got[2] = SignalValue::flag(strm_busy || eng_busy);
        got[3] = SignalValue::flag(strm_busy);
        got[4] = SignalValue::flag(eng_busy);
        got[5] = SignalValue::flag(dut.core.store_path_quiescent_q != 0);
        got[6] = SignalValue::flag(valid);
        got[7] = valid ? SignalValue::scalar(dut.core.wb_warp_q)
                       : SignalValue::dont_care();
        got[8] = valid ? SignalValue::scalar(dut.core.wb_dest_q)
                       : SignalValue::dont_care();
        if (valid) {
            std::array<uint32_t, kLanes> masked{};
            for (int i = 0; i < kLanes; i++) {
                masked[static_cast<size_t>(i)] =
                    wb_known_now[static_cast<size_t>(i)]
                        ? static_cast<uint32_t>(dut.core.wb_data_q[i])
                        : 0u;
            }
            got[9] = SignalValue::words32(masked.data(), kLanes);
        } else {
            got[9] = SignalValue::dont_care();
        }
        std::array<uint32_t, kBanks> strm_masked{};
        for (int b = 0; b < kBanks; b++) {
            strm_masked[static_cast<size_t>(b)] =
                strm_known_now[static_cast<size_t>(b)]
                    ? static_cast<uint32_t>(dut.core.strm_rd_data_q[b])
                    : 0u;
        }
        got[10] = SignalValue::words32(strm_masked.data(), kBanks);
    };

    callbacks.sample_combinational = [](const SmemDut&, Sample&) {};

    // The DUT_INPUT_DROP mutation withholds one cycle's inputs from the DUT
    // alone. Only the two edges whose absence is observable on the VERY NEXT
    // comparison qualify: a dropped push leaves the two FIFOs at different
    // depths, and a dropped take leaves the DUT holding a result the reference
    // released. Naming a cycle whose only live input happens not to matter
    // would make the gate report a mutation it did not catch.
    callbacks.active = [](const Inputs& in) { return in.push || in.wb_take; };

    Harness harness(config, callbacks, stalls);
    seed_scratchpad(harness.dut(), seed, mem);

    // A budget generous enough for every access to be pushed, drained and
    // retired at the worst degree with the longest writeback hold on top.
    const uint64_t budget =
        static_cast<uint64_t>(scenario.accesses) * 120ull + 2000ull;
    while (harness.logical_cycle() < budget) {
        result.divergence = harness.run(64);
        if (result.divergence.has_value()) break;
        if (run_complete) break;
    }
    result.logical = harness.logical_cycle();
    result.real = harness.real_cycle();
    result.comparisons = harness.comparisons();
    result.pushed = pushed;
    result.mutation_fired = harness.mutation_fired();

    if (mutation == Mutation::NONE && !result.divergence.has_value()) {
        // A scenario that compared only a prefix of its own stimulus would
        // report a clean pass over it.
        if (result.pushed != scenario.accesses) {
            result.divergence =
                Divergence{result.real, result.logical, "accesses pushed",
                           std::to_string(scenario.accesses),
                           std::to_string(result.pushed)};
        } else if (result.retired != scenario.accesses) {
            result.divergence =
                Divergence{result.real, result.logical, "accesses retired",
                           std::to_string(scenario.accesses),
                           std::to_string(result.retired)};
        }
    }
    return result;
}

// ===========================================================================
// Directed schedule probes
//
// Absolute cycle counts a lockstep cannot pin: if the RTL and the timing model
// were wrong the same way, comparing them would still pass. These measure the
// unit's own edges against spec §5.7's occupancy and nothing else, with the
// sim's countdown confirming each number independently.
// ===========================================================================

// An access of EXACTLY degree `d`: d active lanes carrying d distinct words
// that all map to one bank, so the bank must serve them one per step. Lanes
// beyond d are inactive, which §2.6 excludes from the residual entirely.
// Parameter order matches tb_smem_unit_common.h's degree_access
// (is_load, d, bank, dest, seed) so a call site moved between the two files
// cannot silently transpose the bank and destination.
Access degree_access(bool is_load, uint32_t d, uint32_t bank, uint32_t dest,
                     uint32_t seed) {
    Access a;
    a.is_load = is_load;
    a.dest = dest;
    a.warp = 5;
    a.active_mask = (d >= 32u) ? 0xFFFFFFFFu : ((1u << d) - 1u);
    for (int i = 0; i < kLanes; i++) {
        const uint32_t row = static_cast<uint32_t>(i) % kRows;
        const uint32_t w = row * kBanks + bank;
        a.addr[static_cast<size_t>(i)] = w << 2;
        a.st_data[static_cast<size_t>(i)] = generated_word(seed, w) ^ 0x5A5Au;
    }
    return a;
}

struct ProbeArm {
    std::string label;
    bool is_load = true;
    uint32_t dest = 5;
    uint32_t degree = 1;
    // Take the held result on the first cycle it is visible (loads only), so
    // the arm can also measure the successor's pop.
    bool take_on_arrival = false;
};

struct ProbeMeasurement {
    uint64_t busy_first = 0;        // first cycle busy reads high
    uint64_t busy_cycles = 0;       // cycles busy stayed high (the occupancy)
    uint64_t wb_first = 0;          // first cycle wb_valid_q reads high
    uint64_t second_busy_first = 0; // first cycle the SUCCESSOR held the port
    uint64_t sim_busy_first = 0;
    uint64_t sim_busy_cycles = 0;
    uint64_t sim_wb_first = 0;
    uint64_t sim_second_busy_first = 0;
};

// Drives one arm into a bare DUT and, cycle for cycle, into a standalone
// SharedMemoryUnit over its own cross-stage FIFO (no grants wired: a null
// back-pointer never blocks, which is what an unowned scratchpad is). Two
// entries are pushed, at cycles 0 and 1, so the successor's pop is measurable
// in the same run.
ProbeMeasurement probe_arm(const ProbeArm& arm, uint32_t seed) {
    ProbeMeasurement out;

    const Access first = degree_access(arm.is_load, arm.degree, 3, arm.dest,
                                       seed);
    const Access second = degree_access(false, 1, 7, 0, seed);

    SmemDut dut;
    dut.rst_n = 0;
    dut.stall = 0;
    Inputs idle;
    drive_smem(dut, idle);
    for (int i = 0; i < 3; i++) {
        dut.clk = 0;
        dut.eval();
        dut.clk = 1;
        dut.eval();
    }
    dut.rst_n = 1;

    gpu_sim::Stats stats;
    gpu_sim::RegFifo<gpu_sim::AddrGenFIFOEntry> fifo;
    gpu_sim::SharedMemoryUnit smem(kBanks, kBramLatency, stats,
                                   /*dual_port=*/true);
    smem.set_shared_mem_fifo(&fifo);

    bool dut_busy_seen = false;
    bool sim_busy_seen = false;
    bool dut_first_done = false;
    bool sim_first_done = false;
    uint64_t dut_busy_run = 0;
    uint64_t sim_busy_run = 0;

    const uint64_t cycles = 2ull * arm.degree + 64ull;
    for (uint64_t cycle = 0; cycle < cycles; cycle++) {
        // ---- what each side presents DURING this cycle ---------------------
        Inputs in;
        if (cycle == 0) {
            in.push = true;
            in.entry = first;
        } else if (cycle == 1) {
            in.push = true;
            in.entry = second;
        }
        drive_smem(dut, in);
        dut.clk = 0;
        dut.eval();

        const bool dut_wb = dut.core.wb_valid_q != 0;
        const bool dut_busy = dut.core.strm_port_busy_q != 0 ||
                              dut.core.eng_wr_port_busy_q != 0;
        const bool sim_wb = smem.current_has_result();
        const bool sim_busy = smem.current_busy();

        if (dut_wb && out.wb_first == 0) out.wb_first = cycle;
        if (sim_wb && out.sim_wb_first == 0) out.sim_wb_first = cycle;

        // The take is applied to both sides on the same cycle: it is a pure
        // read on the sim side and a combinational consume on the DUT's.
        const bool take = arm.take_on_arrival && dut_wb;
        in.wb_take = take;
        drive_smem(dut, in);
        dut.eval();

        if (dut_busy) {
            if (!dut_busy_seen) {
                dut_busy_seen = true;
                out.busy_first = cycle;
            }
            if (!dut_first_done) dut_busy_run++;
        } else if (dut_busy_seen && !dut_first_done) {
            dut_first_done = true;
            out.busy_cycles = dut_busy_run;
        }
        if (dut_first_done && dut_busy && out.second_busy_first == 0) {
            out.second_busy_first = cycle;
        }

        if (sim_busy) {
            if (!sim_busy_seen) {
                sim_busy_seen = true;
                out.sim_busy_first = cycle;
            }
            if (!sim_first_done) sim_busy_run++;
        } else if (sim_busy_seen && !sim_first_done) {
            sim_first_done = true;
            out.sim_busy_cycles = sim_busy_run;
        }
        if (sim_first_done && sim_busy && out.sim_second_busy_first == 0) {
            out.sim_second_busy_first = cycle;
        }

        // ---- advance both sides --------------------------------------------
        dut.clk = 1;
        dut.eval();

        smem.seed_next();
        if (take) (void)smem.consume_result();
        if (in.push) fifo.stage_push(to_sim_entry(in.entry));
        smem.evaluate();
        smem.commit();
        fifo.commit();
    }
    return out;
}

struct ProbeReport {
    std::optional<Divergence> divergence;
    uint64_t arms = 0;
    uint64_t degrees_covered = 0;
};

ProbeReport probe_schedule_invariants(uint32_t seed) {
    ProbeReport report;
    const auto fail = [&](const std::string& what, const std::string& want,
                          const std::string& got) {
        report.divergence = Divergence{0, 0, what, want, got};
        return report;
    };

    std::vector<ProbeArm> arms;
    for (uint32_t d : {1u, 2u, 3u, 8u, 17u, 32u}) {
        arms.push_back({"shst/d=" + std::to_string(d), false, 0, d, false});
        arms.push_back({"x0-shld/d=" + std::to_string(d), true, 0, d, false});
        arms.push_back({"shld/d=" + std::to_string(d), true, 5, d, true});
    }

    for (const ProbeArm& arm : arms) {
        const ProbeMeasurement m = probe_arm(arm, seed);
        report.arms++;

        // The head is valid during cycle 1 and the port is free, so the pop
        // fires at t = 1 and busy_q is first read at t + 1.
        const uint64_t pop = 1;
        if (m.busy_first != pop + 1) {
            return fail(arm.label + ": first busy cycle",
                        std::to_string(pop + 1), std::to_string(m.busy_first));
        }
        if (m.sim_busy_first != m.busy_first) {
            return fail(arm.label + ": first busy cycle (sim)",
                        std::to_string(m.busy_first),
                        std::to_string(m.sim_busy_first));
        }

        // spec §5.7's occupancy: shared_mem_bram_latency_cycles + d bank
        // cycles, charged from t + 1 through t + d + 1 inclusive. A SHLD with
        // dest != 0 additionally holds the port for the one cycle its result is
        // presented before this arm's take frees it -- the loser-holds
        // mechanic's minimum, and the whole of it when the arbiter picks the
        // unit immediately.
        const uint64_t occupancy = kBramLatency + arm.degree +
                                   ((arm.is_load && arm.dest != 0) ? 1u : 0u);
        if (m.busy_cycles != occupancy) {
            return fail(arm.label + ": occupancy (busy cycles)",
                        std::to_string(occupancy),
                        std::to_string(m.busy_cycles));
        }
        if (m.sim_busy_cycles != m.busy_cycles) {
            return fail(arm.label + ": occupancy (sim)",
                        std::to_string(m.busy_cycles),
                        std::to_string(m.sim_busy_cycles));
        }

        if (arm.is_load && arm.dest != 0) {
            // The last capture lands at t + d + 1 and the writeback buffer is
            // set on that same edge, so it is FIRST READ at t + d + 2.
            const uint64_t wb = pop + arm.degree + 2;
            if (m.wb_first != wb) {
                return fail(arm.label + ": first wb_valid_q cycle",
                            std::to_string(wb), std::to_string(m.wb_first));
            }
            if (m.sim_wb_first != m.wb_first) {
                return fail(arm.label + ": first wb_valid_q cycle (sim)",
                            std::to_string(m.wb_first),
                            std::to_string(m.sim_wb_first));
            }
            // The take fires on that cycle, so busy clears at its edge and the
            // successor pops the cycle after -- taking the port one further on.
            if (m.second_busy_first != wb + 2) {
                return fail(arm.label + ": successor's first busy cycle",
                            std::to_string(wb + 2),
                            std::to_string(m.second_busy_first));
            }
        } else {
            // A SHST and an x0-destined SHLD present no writeback ever, and
            // free the port at t + d + 1 -- first read free at t + d + 2, which
            // is also the earliest their successor may pop.
            if (m.wb_first != 0) {
                return fail(arm.label + ": wb_valid_q must never assert", "0",
                            std::to_string(m.wb_first));
            }
            const uint64_t free_at = pop + arm.degree + 2;
            if (m.second_busy_first != free_at + 1) {
                return fail(arm.label + ": successor's first busy cycle",
                            std::to_string(free_at + 1),
                            std::to_string(m.second_busy_first));
            }
        }
        if (m.sim_second_busy_first != m.second_busy_first) {
            return fail(arm.label + ": successor's first busy cycle (sim)",
                        std::to_string(m.second_busy_first),
                        std::to_string(m.sim_second_busy_first));
        }
        report.degrees_covered++;
    }
    return report;
}

// ---------------------------------------------------------------------------
std::vector<Scenario> build_scenarios(size_t accesses) {
    // Regime weights, in Regime order: stride1, broadcast, one-bank,
    // same-bank-k, scattered, grouped, oob-mixed, full-range.
    const std::array<double, kRegimes> mixed{
        {2.0, 1.5, 1.0, 2.0, 2.0, 1.5, 1.0, 0.5}};
    const std::array<double, kRegimes> conflict_heavy{
        {0.5, 0.5, 3.0, 3.0, 1.0, 0.5, 0.5, 0.5}};
    const std::array<double, kRegimes> broadcast_heavy{
        {1.0, 4.0, 0.2, 0.5, 0.5, 3.0, 0.2, 0.2}};
    const std::array<double, kRegimes> oob_heavy{
        {1.0, 0.5, 0.5, 1.0, 1.0, 0.5, 3.0, 3.0}};

    std::vector<Scenario> scenarios;
    const auto add = [&](const char* name,
                         const std::array<double, kRegimes>& regimes,
                         double push, double load_share, double tensor,
                         double copy, double take, uint32_t freeze_period,
                         uint32_t freeze_len) {
        Scenario scenario;
        scenario.name = name;
        scenario.accesses = accesses;
        scenario.regimes = regimes;
        scenario.push_density = push;
        scenario.load_share = load_share;
        scenario.tensor_density = tensor;
        scenario.copy_density = copy;
        scenario.take_density = take;
        scenario.freeze_period = freeze_period;
        scenario.freeze_len = freeze_len;
        scenarios.push_back(std::move(scenario));
    };

    // The mutation gate runs one iteration of the FIRST scenario, so it is the
    // one with every axis live at once: both grants contending, a saturated
    // decoupling FIFO, withheld writebacks and producer-freeze windows.
    add("mixed/all-live", mixed, 0.8, 0.5, 0.10, 0.12, 0.4, 40, 6);
    // Loads only, with the streamer contending hard: the read-port grant is
    // the sole thing between a queued SHLD and its drain, so this is where a
    // pop that ignored the acquire wire shows up.
    add("load-storm/stream-pressure", mixed, 0.9, 1.0, 0.30, 0.0, 0.6, 0, 0);
    // Stores only, with the copy engine contending hard: the mirror of the
    // above on the write-port side.
    add("store-storm/engine-pressure", mixed, 0.9, 0.0, 0.0, 0.35, 0.9, 0, 0);
    // Conflict-heavy: long drains, so a streamer read or an engine write lands
    // deep inside a drain window rather than beside a one-cycle access.
    add("conflict-heavy/mixed", conflict_heavy, 0.6, 0.5, 0.15, 0.15, 0.5, 0, 0);
    // Broadcast-heavy: single-step drains at the maximum pop rate, which is
    // where a successor popping one cycle early or late is most visible.
    add("broadcast-heavy/dense", broadcast_heavy, 1.0, 0.6, 0.08, 0.08, 0.8,
        0, 0);
    // Out-of-range and misaligned traffic: the no-fault path, where a lane
    // elects and merges normally but performs no bank access. Pushed sparsely
    // so the decoupling FIFO spends most of its time at a PARTIAL occupancy
    // rather than pinned at its depth, which is the only regime in which a
    // size_q that counted wrong by one would still look plausible.
    add("oob/no-fault", oob_heavy, 0.22, 0.5, 0.10, 0.10, 0.5, 0, 0);
    // Writeback starvation: the loser-holds path held far past any drain, with
    // the queue backing up to full behind it.
    add("wb-starvation/full-fifo", mixed, 1.0, 0.9, 0.05, 0.05, 0.05, 0, 0);
    // Producer-freeze windows over a busy unit: the freeze-exemption axis, in
    // the only form a unit with no stall port has one.
    add("producer-freeze/mixed", mixed, 0.7, 0.5, 0.12, 0.12, 0.5, 24, 10);
    return scenarios;
}

}  // namespace

int main(int argc, char** argv) {
    Verilated::commandArgs(argc, argv);

    // One argument of this executable's own, stripped before the shared parser
    // sees it.
    std::string only_scenario;
    std::vector<char*> forwarded;
    forwarded.reserve(static_cast<size_t>(argc));
    for (int i = 0; i < argc; ++i) {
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
            "lockstep_smem_unit: drives constrained-random legal SIMT / "
            "streamer / copy-engine / writeback-arbiter traffic into "
            "rtl/core/smem_unit.sv and into the sim's own SharedMemoryUnit "
            "object (with a real TensorUnit and CopyEngine as the two grant "
            "partners), comparing every declared output every cycle, and "
            "measures the unit's occupancy at its own edges. Adds "
            "--scenario=<name>, which runs one named scenario instead of the "
            "whole sweep. --mutate=freeze-skew is inapplicable: this unit has "
            "no stall port, so no cycle is ever frozen.");
    } catch (const std::exception& error) {
        std::cerr << "lockstep_smem_unit: " << error.what() << "\n";
        return 2;
    }
    if (options.mutation == Mutation::FREEZE_SKEW) {
        std::cerr << "lockstep_smem_unit: --mutate=freeze-skew is inapplicable "
                     "-- smem_unit has no stall port, so the sweep never "
                     "freezes a cycle and there is nothing to skew\n";
        return 2;
    }

    // ---- the directed occupancy probes --------------------------------------
    const ProbeReport probes = probe_schedule_invariants(options.seed);
    if (probes.divergence.has_value()) {
        std::cout << "PROBE occupancy-invariants\n";
        return report_divergence(*probes.divergence);
    }
    std::cout << "PROBE smem_unit arms=" << probes.arms
              << " occupancy_checks=" << probes.degrees_covered << "\n";

    const uint64_t iterations = options.iterations != 0 ? options.iterations : 2;
    std::vector<Scenario> scenarios = build_scenarios(150);
    if (!only_scenario.empty()) {
        std::vector<Scenario> selected;
        for (const Scenario& scenario : scenarios) {
            if (scenario.name == only_scenario) selected.push_back(scenario);
        }
        if (selected.empty()) {
            std::cerr << "lockstep_smem_unit: no scenario named '"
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
                result = run_scenario(scenario, seed, options.mutation);
            } catch (const std::exception& error) {
                std::cerr << "lockstep_smem_unit: scenario " << scenario.name
                          << " seed 0x" << std::hex << seed << std::dec << ": "
                          << error.what() << "\n";
                return 2;
            }
            totals.logical += result.logical;
            totals.real += result.real;
            totals.comparisons += result.comparisons;
            totals.pushed += result.pushed;
            totals.retired += result.retired;
            totals.loads += result.loads;
            totals.stores += result.stores;
            totals.x0_loads += result.x0_loads;
            totals.conflicts += result.conflicts;
            totals.worst_case += result.worst_case;
            totals.oob_lanes += result.oob_lanes;
            totals.misaligned_lanes += result.misaligned_lanes;
            totals.fifo_full_cycles += result.fifo_full_cycles;
            totals.wb_hold_cycles += result.wb_hold_cycles;
            totals.long_holds += result.long_holds;
            totals.blocked_load_pops += result.blocked_load_pops;
            totals.blocked_store_pops += result.blocked_store_pops;
            totals.acquire_races += result.acquire_races;
            totals.strm_reads += result.strm_reads;
            totals.eng_writes += result.eng_writes;
            totals.store_during_stream += result.store_during_stream;
            totals.load_during_eng_write += result.load_during_eng_write;
            totals.rdw_corners += result.rdw_corners;
            totals.frozen_cycles += result.frozen_cycles;
            totals.frozen_busy_cycles += result.frozen_busy_cycles;
            totals.wb_lane_compares += result.wb_lane_compares;
            totals.strm_bank_compares += result.strm_bank_compares;
            mutation_fired = mutation_fired || result.mutation_fired;
            if (result.divergence.has_value()) {
                std::cout << "SCENARIO " << scenario.name << " seed=0x"
                          << std::hex << seed << std::dec << "\n";
                return report_divergence(*result.divergence);
            }
        }
    }

    if (options.mutation != Mutation::NONE && !mutation_fired) {
        std::cerr << "lockstep_smem_unit: --mutate="
                  << mutation_name(options.mutation)
                  << " never found a cycle to perturb; the gate did not run\n";
        return 2;
    }

    // ---- the vacuity self-check ---------------------------------------------
    // A sweep that never conflicted a bank, never reached the 32-way worst
    // case, never dropped an x0 load, never touched an out-of-range or
    // misaligned lane, never filled the decoupling FIFO, never withheld a
    // writeback, never blocked a pop behind either grant, never landed on the
    // acquire race, never overlapped a drain with the other port's traffic,
    // never reached the read-during-write corner and never froze its producers
    // proved nothing about the corners it exists to reach, however many cycles
    // it burned. It applies to the WHOLE sweep: a single named scenario is
    // deliberately narrow.
    if (options.mutation == Mutation::NONE && only_scenario.empty()) {
        if (totals.loads == 0 || totals.stores == 0 || totals.x0_loads == 0 ||
            totals.conflicts == 0 || totals.worst_case == 0 ||
            totals.oob_lanes == 0 || totals.misaligned_lanes == 0 ||
            totals.fifo_full_cycles == 0 || totals.wb_hold_cycles == 0 ||
            totals.long_holds == 0 || totals.blocked_load_pops == 0 ||
            totals.blocked_store_pops == 0 || totals.acquire_races == 0 ||
            totals.strm_reads == 0 || totals.eng_writes == 0 ||
            totals.store_during_stream == 0 ||
            totals.load_during_eng_write == 0 || totals.rdw_corners == 0 ||
            totals.frozen_busy_cycles == 0 || totals.wb_lane_compares == 0 ||
            totals.strm_bank_compares == 0) {
            std::cerr << "lockstep_smem_unit: the sweep never reached a load ("
                      << totals.loads << "), a store (" << totals.stores
                      << "), an x0 load (" << totals.x0_loads
                      << "), a bank conflict (" << totals.conflicts
                      << "), the 32-way worst case (" << totals.worst_case
                      << "), an out-of-range lane (" << totals.oob_lanes
                      << "), a misaligned lane (" << totals.misaligned_lanes
                      << "), a full FIFO (" << totals.fifo_full_cycles
                      << "), a withheld writeback (" << totals.wb_hold_cycles
                      << "), a 30+ cycle hold (" << totals.long_holds
                      << "), a stream-blocked load pop ("
                      << totals.blocked_load_pops
                      << "), an engine-blocked store pop ("
                      << totals.blocked_store_pops << "), an acquire race ("
                      << totals.acquire_races << "), a streamer read ("
                      << totals.strm_reads << "), an engine write ("
                      << totals.eng_writes << "), a store draining under a "
                         "stream (" << totals.store_during_stream
                      << "), a load draining under an engine write ("
                      << totals.load_during_eng_write
                      << "), a read-during-write corner (" << totals.rdw_corners
                      << "), a producer-frozen busy cycle (" << totals.frozen_busy_cycles
                      << "), a compared writeback lane ("
                      << totals.wb_lane_compares
                      << ") or a compared stream bank ("
                      << totals.strm_bank_compares << ")\n";
            return 2;
        }
    }

    std::cout << "LOCKSTEP smem_unit PASS seed=0x" << std::hex << options.seed
              << std::dec << " iterations=" << iterations
              << " scenarios=" << scenarios.size()
              << " logical_cycles=" << totals.logical
              << " real_cycles=" << totals.real
              << " accesses=" << totals.retired << " loads=" << totals.loads
              << " stores=" << totals.stores << " x0_loads=" << totals.x0_loads
              << " conflicts=" << totals.conflicts
              << " worst_case=" << totals.worst_case
              << " oob_lanes=" << totals.oob_lanes
              << " misaligned_lanes=" << totals.misaligned_lanes
              << " fifo_full_cycles=" << totals.fifo_full_cycles
              << " wb_hold_cycles=" << totals.wb_hold_cycles
              << " long_holds=" << totals.long_holds
              << " blocked_load_pops=" << totals.blocked_load_pops
              << " blocked_store_pops=" << totals.blocked_store_pops
              << " acquire_races=" << totals.acquire_races
              << " strm_reads=" << totals.strm_reads
              << " eng_writes=" << totals.eng_writes
              << " store_during_stream=" << totals.store_during_stream
              << " load_during_eng_write=" << totals.load_during_eng_write
              << " rdw_corners=" << totals.rdw_corners
              << " producer_frozen_cycles=" << totals.frozen_cycles
              << " producer_frozen_busy_cycles=" << totals.frozen_busy_cycles
              << " wb_lane_compares=" << totals.wb_lane_compares
              << " strm_bank_compares=" << totals.strm_bank_compares
              << " signal_comparisons=" << totals.comparisons << "\n";
    return 0;
}
