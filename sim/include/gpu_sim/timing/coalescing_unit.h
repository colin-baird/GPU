#pragma once

#include "gpu_sim/timing/ldst_unit.h"
#include "gpu_sim/timing/cache.h"
#include "gpu_sim/timing/execution_unit.h"
#include "gpu_sim/timing/load_gather_buffer.h"
#include "gpu_sim/timing/scoreboard.h"
#include "gpu_sim/stats.h"
#include <array>
#include <optional>

namespace gpu_sim {

// Number of unique `line_size`-byte lines a warp's ACTIVE lane addresses touch
// (1..popcount(active_mask)), computed by the same leader-election grouping
// the coalescing unit uses to issue line requests. Inactive lanes (cleared in
// `active_mask`, §2.6) contribute no addresses and generate no line requests.
// `active_mask` defaults to all-ones so a uniform (non-divergent) caller is
// bit-identical to the pre-divergence behavior. Shared with the trace layer's
// fully-coalesced flag (count == 1) so the histogram accounting and the trace
// flag cannot drift apart.
uint32_t unique_line_count(const std::array<uint32_t, WARP_SIZE>& addresses,
                           uint32_t line_size,
                           uint32_t active_mask = 0xFFFFFFFFu);

// Line-byte -> bank mapping of the banked L1 lane<->line datapath
// (SimConfig::l1_bank_map). All lanes of one line request share a line, so
// only byte-address bits [6:0] matter: QUARTER groups a line's words by
// word_index >> 3 (contiguous 32-byte quarters, addr bits [6:5]) -- the
// architectural mapping (spec §5.3); INTERLEAVED groups by word_index & 3
// (addr bits [3:2]), retained for A/B.
enum class L1BankMap : uint8_t { QUARTER, INTERLEAVED };

// Banked L1 data-array geometry: a 128-byte line splits into 4 quarter banks
// of 8 words, and the lane<->line network serves up to 8 lanes of arbitrary
// gather/scatter against a single quarter per beat.
inline constexpr uint32_t kL1LineBanks = 4;
inline constexpr uint32_t kL1BankPortLanes = 8;

// Raw DYNAMIC packing of `lane_mask`'s lanes of `addresses` on the banked
// lane<->line datapath: sum over banks of
// ceil(lanes_in_bank / kL1BankPortLanes), in [1, 7] for a non-empty mask
// (only one bank is served per beat, so concentration packs tightly and thin
// spreading fragments). This scheme assumes cross-phase repacking hardware
// the architecture does not build -- it is the packing lower bound, kept for
// A/B against the architectural fixed-phase walk below. It is the PACKING,
// not the charge: the cache charges
// max(WARP_SIZE / line_port_beat_lanes, packing) -- the whole-warp crossing
// is the floor and there is no population-dependent early exit, so quarter
// spreading only ever adds beats (L1Cache::resolve_port_beats).
// Lanes are naturally aligned (misalignment is a fatal panic), so each lane
// maps to exactly one bank and duplicate-word (broadcast) lanes still count
// per lane -- the port moves a value per lane in either direction. Pure;
// shared by the charge path (CoalescingUnit staging when l1_banked_line_port
// is on and l1_bank_packing is DYNAMIC) and the unconditional would-cost
// stats, like unique_line_count above.
uint32_t l1_bank_group_beat_count(const std::array<uint32_t, WARP_SIZE>& addresses,
                                  uint32_t lane_mask, L1BankMap bank_map);

// Beat-formation scheme of the banked datapath (SimConfig::l1_bank_packing).
// PHASED: the architectural walk (spec §5.3) -- beats follow the fixed lane
// phases (lanes 0-7, 8-15, 16-23, 24-31) with per-phase quarter
// serialization and no cross-phase repacking. DYNAMIC: beats are
// arbitrarily elected 8-lane single-quarter groups (the cross-phase
// election/repacking hardware the architecture declines to build), retained
// for A/B.
enum class L1BankPacking : uint8_t { DYNAMIC, PHASED };

// Beats the banked datapath needs under the PHASED scheme: the sequencer
// walks the WARP_SIZE / kL1BankPortLanes fixed lane phases in ascending
// order, and a phase whose active lanes span multiple banks serializes one
// beat per touched bank in ascending bank order (each beat's lanes are the
// phase's subset in that bank -- at most kL1BankPortLanes lanes, one bank,
// so always legal). An empty or single-bank phase costs its one beat -- the
// walk has no early exit, which keeps the whole-warp floor at 4 beats.
// Returns sum over phases of max(1, popcount(banks touched)), in [4, 16];
// equal to 4 exactly when the simple "first 8 lanes first" order needs no
// repacking anywhere. Pure; peer of l1_bank_group_beat_count, shared by the
// charge path and the unconditional packing counters.
uint32_t l1_fixed_phase_beat_count(const std::array<uint32_t, WARP_SIZE>& addresses,
                                   uint32_t lane_mask, L1BankMap bank_map);

// ── Coalescing-unit pipeline depths (spec §5.2) ─────────────────────────────
// One entry's progress through a slot, with X the cycle its meta head becomes
// visible at the decoupling FIFO and the slot free to take it:
//
//   X                the start decision (the gate below)
//   X+1 .. X+BEATS   the unload beats; the last carries the FIFO's meta pop,
//                    seeds the residual from the entry's active mask and arms
//                    the gather claim
//   X+BEATS+1        ELECT — the leader's line address is registered
//   X+BEATS+2        MATCH — the 32 parallel line compares register the group
//   X+BEATS+3        the line request stands at the cache's client face
//
// so a cold start or a lone entry stands its first request BEATS+3 cycles
// after the head appears. Every LATER group of the same entry stands at
// OUTCOME+1 instead: its ELECT/MATCH pair ran in the SHADOW of the
// predecessor's attempt — the residual it is elected from is settled from that
// attempt's MATCH edge to its outcome — so the outcome edge only PROMOTES the
// standing pair. The intra-entry group cadence is therefore the cache's own
// client recurrence (six for a granted attempt, five for an allocate-only
// one), not the election's eight.
constexpr uint32_t LSU_COAL_START_DECISION_CYCLES = 1;
constexpr uint32_t LSU_COAL_ELECTION_CYCLES = 2;

// Cycles from a line request's acceptance to its outcome at the client face.
// The unit does NOT count these: it consumes the cache's registered outcome
// channel, so an attempt that waits in place — an allocate held MSHR_FULL, a
// grant that loses the lane<->line network — retires exactly when the cache
// resolved it rather than on a nominal schedule. The two constants below are
// the UNOBSTRUCTED schedules, derived from the cache's own pipeline depths so
// they cannot drift from it, and they are what the front-end cadences below
// are read off:
//
//   GRANTED    the disposition wins the array command rank
//              L1_CLIENT_GRANT_LATENCY_CYCLES after the accept, and the
//              response is registered off that grant.
//   ALLOCATED  a command that only allocates never reaches the array rank: the
//              file allocates L1_ACT_LATENCY_CYCLES after the accept and the
//              response is registered off the allocate — one cycle earlier.
//
// The residual advances on the outcome, and the successor the shadow election
// already stood is presented on the next cycle, so a retired request's
// successor stands exactly one cycle after its predecessor's outcome.
constexpr uint32_t LSU_COAL_GRANTED_OUTCOME_CYCLES =
    L1_CLIENT_GRANT_LATENCY_CYCLES + 1;
constexpr uint32_t LSU_COAL_ALLOC_OUTCOME_CYCLES = L1_ACT_LATENCY_CYCLES + 1;

// The two symmetric entry slots of §5.2's RTL note. The senior slot owns the
// cache's client face; the junior unloads and elects the next FIFO entry
// underneath the senior's attempt and parks until the seat frees.
inline constexpr uint32_t kCoalSlots = 2;

// A slot's position in the flow of §5.2. EMPTY slots are available to the
// start gate; only the senior ever reaches PRESENT or WAIT.
enum class CoalSlotState : uint8_t {
    EMPTY,
    UNLOAD,
    ELECT,
    MATCH,
    READY,
    PRESENT,
    WAIT
};

// One entry slot: the warp's addresses, the lanes it has left, and the elected
// group standing on (or waiting for) the client face.
struct CoalSlot {
    CoalSlotState state = CoalSlotState::EMPTY;
    AddrGenFIFOEntry entry{};
    // Lanes of `entry` not yet serviced. Seeded from the warp's active mask
    // (§2.6) on the last unload beat and cleared per retired line request.
    uint32_t residual = 0;
    // Unload beats still owed.
    uint32_t unload_left = 0;
    // The gather entry this load claimed, chosen at the last unload beat as
    // the lowest free entry of the warp's set and latched here for the whole
    // entry (§5.2.1). It rides the claim and every one of this entry's line
    // request tags, so a fill can never reach a row the claim did not arm. A
    // store latches it and never uses it — it claims nothing.
    uint32_t gather_entry = 0;
    // The elected group: the leader lane and the lanes aliasing its line.
    uint32_t leader_lane = 0;
    uint32_t lane_mask = 0;
    // The banked lane<->line packing of `lane_mask`, staged with the command.
    uint8_t port_beat_cost = 0;
};

class CoalescingUnit : public RegisteredStage {
public:
    // The three trailing parameters select the banked lane<->line charge
    // (SimConfig::l1_banked_line_port / l1_bank_map / l1_bank_packing);
    // TimingModel passes the configured values. The parameter defaults are
    // the unbanked anchor, for unit tests that construct the stage directly
    // and want the unconditional charge without naming it.
    CoalescingUnit(LdStUnit& ldst, L1Cache& cache, LoadGatherBufferFile& gather_file,
                   uint32_t line_size, Stats& stats,
                   bool l1_banked_line_port = false,
                   L1BankMap l1_bank_map = L1BankMap::QUARTER,
                   L1BankPacking l1_bank_packing = L1BankPacking::DYNAMIC);

    // Pulls the next load/store FIFO entry and drives cache transactions.
    // Loads never produce writebacks here — the gather buffer emits them.
    void seed_next() { seed_all(); }
    void evaluate();
    void commit();
    void reset();
    // Idle means neither slot holds an entry.
    bool is_idle() const {
        for (const auto& s : slots_.current()) {
            if (s.state != CoalSlotState::EMPTY) return false;
        }
        return true;
    }
    std::optional<uint32_t> active_warp() const {
        const CoalSlot& s = slots_.current()[senior_sel_.current()];
        if (s.state == CoalSlotState::EMPTY) return std::nullopt;
        return s.entry.warp_id;
    }
    // Residual lane mask of the SENIOR slot: lanes of the warp holding the
    // cache's client face that are not yet serviced. Seeded from the warp's
    // active mask (trace.active_mask, §2.6) on the entry's last unload beat --
    // an inactive lane carries a stale address and must generate no line
    // request -- and cleared at each accepted request's outcome; empty (0)
    // means the warp is fully serviced.
    uint32_t residual_mask() const {
        return slots_.current()[senior_sel_.current()].residual;
    }
    // The SENIOR slot's entry -- the one whose line requests are on the cache's
    // client face -- or nullptr when the senior slot is empty.
    const AddrGenFIFOEntry* current_entry() const {
        const CoalSlot& s = slots_.current()[senior_sel_.current()];
        return s.state == CoalSlotState::EMPTY ? nullptr : &s.entry;
    }
    // Slot view for tests and trace: the committed slot state.
    const CoalSlot& current_slot(uint32_t index) const {
        return slots_.current()[index];
    }
    uint32_t current_senior_slot() const { return senior_sel_.current(); }

    // Wires the per-warp outstanding-LSU counter §4.3's issue gate reads. This
    // unit publishes the ENTRY-RETIRE event — the only completion a store
    // entry has, and the only one a fully inactive load has either (§5.2).
    // Null in unit fixtures => no event is published.
    void set_scoreboard(Scoreboard* scoreboard) { scoreboard_ = scoreboard; }

    // Cross-stage addr-gen FIFO back-pointer. The FIFO is declared as a
    // direct member of TimingModel (a peer of CoalescingUnit and the
    // producer LdStUnit, not a member of either); TimingModel hands a
    // back-pointer to both stages at construction. CoalescingUnit::evaluate()
    // calls stage_pop() directly on it (unconditionally — modulo its own pop
    // decision), and the cross-stage commit pass on TimingModel applies the
    // pop. nullptr-tolerant for unit tests that exercise this stage in
    // isolation.
    void set_addr_gen_fifo(RegFifo<AddrGenFIFOEntry>* fifo) {
        addr_gen_fifo_ = fifo;
    }

private:
    // One iteration of §5.2's leader election over a slot's working register,
    // registered into that slot's presentation pair.
    void elect_group(CoalSlot& slot) const;
    // Stage the slot's elected group on the cache's client face.
    void stage_command(const CoalSlot& slot);
    // Publish §5.2's entry-retire event for an entry that will produce no
    // gather writeback — every store, and a fully inactive load.
    void retire_entry(const AddrGenFIFOEntry& entry);
    // The banked lane<->line would-cost counters, charged once per accepted
    // line request.
    void record_accepted_request(const CoalSlot& slot);

    LdStUnit& ldst_;                     // back-pointer
    L1Cache& cache_;                     // back-pointer
    LoadGatherBufferFile& gather_file_;  // back-pointer
    Scoreboard* scoreboard_ = nullptr;   // back-pointer
    uint32_t line_size_;                 // config
    Stats& stats_;                       // back-pointer
    bool l1_banked_line_port_;           // config
    L1BankMap l1_bank_map_;              // config
    L1BankPacking l1_bank_packing_;      // config

    // Unload beats per entry -- the decoupling FIFO is beat-shaped to the
    // AGU's adder-bank width, so an entry arrives BEAT_LANES lanes at a time.
    uint32_t unload_beats_;              // config

    // Durable cross-cycle coalescing state, wrapped as Reg<T> for
    // type-system enforcement of the staged-write / latched-read discipline.
    // evaluate() reads .next() (the seeded staged value), computes the whole
    // next-state array from it, and commit_all() flips at the cycle boundary.
    // Public accessors read .current() so cross-module readers (tests, trace)
    // see committed state.
    Reg<std::array<CoalSlot, kCoalSlots>> slots_;
    // The seat: which slot owns the cache's client face. It hands over on the
    // senior's free and is re-pointed at an admitted slot whenever that slot
    // becomes the sole occupant, so it names an occupied slot whenever either
    // slot is occupied, and the OLDER one whenever both are.
    Reg<uint32_t> senior_sel_;

    // cmd_in_flight_ tracks whether a cmd was staged into cache last cycle
    // (so this cycle's cache.next_cmd_ready() is meaningful). Set at the
    // bottom of evaluate when we stage; cleared at the top of evaluate after
    // we read the ack. Cross-cycle durable — read at top of next evaluate.
    Reg<bool> cmd_in_flight_;

    // Back-pointer to the cross-stage addr-gen FIFO owned by TimingModel.
    // evaluate() calls stage_pop() directly; the pop applies at the ungated
    // cross-stage commit pass. nullptr-tolerant for unit tests.
    RegFifo<AddrGenFIFOEntry>* addr_gen_fifo_ = nullptr;  // back-pointer: the FIFO itself is enrolled and committed at the TimingModel-owned cross-stage commit pass.
};

} // namespace gpu_sim
