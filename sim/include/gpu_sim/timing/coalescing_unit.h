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

// Number of unique `line_size`-byte lines the lanes in `active_mask` touch
// (1..popcount(active_mask), §2.6, §5.2), by the coalescer's leader election.
// Shared by the unique-lines histogram and the trace's fully-coalesced flag.
uint32_t unique_line_count(const std::array<uint32_t, WARP_SIZE>& addresses,
                           uint32_t line_size,
                           uint32_t active_mask = 0xFFFFFFFFu);

// Line-byte -> bank mapping of the banked L1 lane<->line datapath
// (SimConfig::l1_bank_map). QUARTER, the architectural mapping (§5.3), takes
// address bits [6:5] (contiguous 32-byte quarters); INTERLEAVED takes bits
// [3:2] and is an A/B arm with no hardware counterpart.
enum class L1BankMap : uint8_t { QUARTER, INTERLEAVED };

// Banked L1 data-array geometry (§5.3): a line's quarter banks, and the lanes
// the lane<->line network serves against one quarter per beat.
inline constexpr uint32_t kL1LineBanks = 4;
inline constexpr uint32_t kL1BankPortLanes = 8;

// DYNAMIC packing of `lane_mask`'s lanes (an A/B lower bound assuming
// cross-phase repacking the architecture does not build): sum over banks of
// ceil(lanes_in_bank / kL1BankPortLanes), in [1, 7]. Broadcast lanes count per
// lane. This is the packing, not the charge; the cache charges
// max(WARP_SIZE / line_port_beat_lanes, packing) (L1Cache::resolve_port_beats).
uint32_t l1_bank_group_beat_count(const std::array<uint32_t, WARP_SIZE>& addresses,
                                  uint32_t lane_mask, L1BankMap bank_map);

// Beat-formation scheme of the banked datapath (SimConfig::l1_bank_packing).
// PHASED is the architectural walk (§5.3); DYNAMIC is an A/B arm with no
// hardware counterpart.
enum class L1BankPacking : uint8_t { DYNAMIC, PHASED };

// PHASED packing (§5.3): over the WARP_SIZE / kL1BankPortLanes fixed lane
// phases, sum of max(1, banks touched by the phase's lanes in `lane_mask`),
// in [4, 16]. An empty or single-bank phase still costs its one beat.
uint32_t l1_fixed_phase_beat_count(const std::array<uint32_t, WARP_SIZE>& addresses,
                                   uint32_t lane_mask, L1BankMap bank_map);

// Coalescing-unit pipeline depths; the slot schedule is the table in §5.2. A
// cold or lone entry stands its first request START + BEATS + ELECTION cycles
// after its FIFO head appears; a later group of the same entry stands one
// cycle after its predecessor's outcome (§5.2's shadow election).
constexpr uint32_t LSU_COAL_START_DECISION_CYCLES = 1;
constexpr uint32_t LSU_COAL_ELECTION_CYCLES = 2;

// Unobstructed cycles from a line request's acceptance to its outcome: the
// response registers one cycle after the grant (GRANTED) or after the
// allocate (ALLOCATED). The unit does not count these; it consumes the cache's
// registered outcome (§5.3.3), so an attempt that waits in place retires when
// the cache resolves it. Intra-entry cadence is each value + 1.
constexpr uint32_t LSU_COAL_GRANTED_OUTCOME_CYCLES =
    L1_CLIENT_GRANT_LATENCY_CYCLES + 1;
constexpr uint32_t LSU_COAL_ALLOC_OUTCOME_CYCLES = L1_ACT_LATENCY_CYCLES + 1;

// The two symmetric entry slots of §5.2. The senior owns the client face; the
// junior unloads and elects the next entry, then parks until the seat frees.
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
    // Lanes of `entry` not yet serviced: seeded from the active mask (§2.6) on
    // the last unload beat, cleared per retired line request.
    uint32_t residual = 0;
    // Unload beats still owed.
    uint32_t unload_left = 0;
    // The gather entry a load claimed at its last unload beat (§5.2.1); it
    // rides every one of the entry's line request tags. Unused by a store.
    uint32_t gather_entry = 0;
    // The elected group: the leader lane and the lanes aliasing its line.
    uint32_t leader_lane = 0;
    uint32_t lane_mask = 0;
    // The banked lane<->line packing of `lane_mask`, staged with the command.
    uint8_t port_beat_cost = 0;
};

using CoalSlotArray = std::array<CoalSlot, kCoalSlots>;

// Start-of-cycle slot facts for evaluate()'s passes.
struct CoalCycleView {
    std::array<CoalSlotState, kCoalSlots> state_at_start{};
    std::array<uint32_t, kCoalSlots> warp_at_start{};
    std::array<bool, kCoalSlots> freeing{};
    uint32_t sen = 0;
};

// The coalescing unit (§5.2; rtl/core/lsu_coalescer.sv): two entry slots and
// one seat, leader-election line requests one at a time on the L1 client face,
// and §5.2's entry-retire event for entries that produce no gather writeback.
// evaluate() is a next-state function of the seeded slot array and consumes
// the cache's registered outcome; the unit has no writeback-stall gate, so it
// runs outside the freeze (§8). The addr-gen FIFO it pops is owned by
// TimingModel, which applies the pop at its ungated cross-stage commit pass
// and resets the FIFO. The scoreboard and FIFO pointers may be null (unit
// tests); a null scoreboard publishes no entry-retire.
class CoalescingUnit : public RegisteredStage {
public:
    // The trailing parameters select the banked lane<->line charge; the
    // defaults are the unbanked charge.
    CoalescingUnit(LdStUnit& ldst, L1Cache& cache, LoadGatherBufferFile& gather_file,
                   uint32_t line_size, Stats& stats,
                   bool l1_banked_line_port = false,
                   L1BankMap l1_bank_map = L1BankMap::QUARTER,
                   L1BankPacking l1_bank_packing = L1BankPacking::DYNAMIC);

    // Loads never produce writebacks here; the gather buffer emits them.
    void seed_next() { seed_all(); }
    void evaluate();
    void commit();
    void reset();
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
    // The senior slot's residual lane mask; 0 when the senior is fully
    // serviced or empty.
    uint32_t residual_mask() const {
        return slots_.current()[senior_sel_.current()].residual;
    }
    const AddrGenFIFOEntry* current_entry() const {
        const CoalSlot& s = slots_.current()[senior_sel_.current()];
        return s.state == CoalSlotState::EMPTY ? nullptr : &s.entry;
    }
    // Slot view for tests and trace: the committed slot state.
    const CoalSlot& current_slot(uint32_t index) const {
        return slots_.current()[index];
    }
    uint32_t current_senior_slot() const { return senior_sel_.current(); }

    // The §4.3 per-warp outstanding-LSU counter that receives the
    // entry-retire event.
    void set_scoreboard(Scoreboard* scoreboard) { scoreboard_ = scoreboard; }

    // back-pointer: the addr-gen FIFO shared with the producer LdStUnit.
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
    // line request under both mappings and both packings.
    void record_accepted_request(const CoalSlot& slot);
    void take_outcome(CoalSlotArray& slots, CoalCycleView& view);
    void take_acceptance(CoalSlotArray& slots, const CoalCycleView& view);
    bool step_unload(CoalSlotArray& slots, CoalCycleView& view);
    void step_start_gate(CoalSlotArray& slots, const CoalCycleView& view,
                         bool unload_path_busy);
    uint32_t step_seat(const CoalSlotArray& slots, const CoalCycleView& view) const;
    void step_presentation(CoalSlotArray& slots, uint32_t next_sen);

    LdStUnit& ldst_;                     // back-pointer
    L1Cache& cache_;                     // back-pointer
    LoadGatherBufferFile& gather_file_;  // back-pointer
    Scoreboard* scoreboard_ = nullptr;   // back-pointer
    uint32_t line_size_;                 // config
    Stats& stats_;                       // back-pointer
    bool l1_banked_line_port_;           // config
    L1BankMap l1_bank_map_;              // config
    L1BankPacking l1_bank_packing_;      // config

    // Unload beats per entry: the addr-gen FIFO's beat count (§5.1).
    uint32_t unload_beats_;              // config

    Reg<CoalSlotArray> slots_;
    // The seat: the slot owning the client face. Names an occupied slot
    // whenever either is occupied, and the older one when both are.
    Reg<uint32_t> senior_sel_;

    // A command was staged last cycle, so this cycle's
    // cache.next_cmd_ready() answers it.
    Reg<bool> cmd_in_flight_;

    RegFifo<AddrGenFIFOEntry>* addr_gen_fifo_ = nullptr;  // back-pointer
};

} // namespace gpu_sim
