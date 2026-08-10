#pragma once

#include "gpu_sim/timing/ldst_unit.h"
#include "gpu_sim/timing/cache.h"
#include "gpu_sim/timing/execution_unit.h"
#include "gpu_sim/timing/load_gather_buffer.h"
#include "gpu_sim/stats.h"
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
    bool is_idle() const { return !processing_.current(); }
    std::optional<uint32_t> active_warp() const {
        if (!processing_.current()) return std::nullopt;
        return current_entry_.current().warp_id;
    }
    // Residual lane mask: lanes of the current warp not yet serviced. Seeded
    // from the warp's active mask (trace.active_mask, §2.6) on pull -- an
    // inactive lane carries a stale address and must generate no line
    // request -- and cleared per leader-elected line request as the cache
    // accepts them; empty (0) means the warp is fully serviced.
    uint32_t residual_mask() const { return residual_mask_.current(); }
    const AddrGenFIFOEntry* current_entry() const {
        return processing_.current() ? &current_entry_.current() : nullptr;
    }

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
    LdStUnit& ldst_;                     // back-pointer
    L1Cache& cache_;                     // back-pointer
    LoadGatherBufferFile& gather_file_;  // back-pointer
    uint32_t line_size_;                 // config
    Stats& stats_;                       // back-pointer
    bool l1_banked_line_port_;           // config
    L1BankMap l1_bank_map_;              // config
    L1BankPacking l1_bank_packing_;      // config

    // Durable cross-cycle coalescing state, wrapped as Reg<T> for
    // type-system enforcement of the staged-write / latched-read discipline.
    // evaluate() reads .next() (the seeded staged value), mutates in place
    // via next_mut() / set_next, and commit_all() flips at the cycle
    // boundary. Public accessors read .current() so cross-module readers
    // (tests, trace) see committed state.
    Reg<bool> processing_;
    Reg<AddrGenFIFOEntry> current_entry_;
    // Leader-election coalescing state. residual_mask_ holds the lanes of
    // current_entry_ not yet serviced; it is initialized to all 32 lanes on
    // pull and has its leader-matched lanes cleared each cycle the cache
    // accepts a line request (lanes advance only on an accepted request, the
    // same advance-on-ready discipline a per-lane drain would use). When it
    // reaches 0 the warp is fully serviced.
    Reg<uint32_t> residual_mask_;

    // cmd_in_flight_ tracks whether a cmd was staged into cache last cycle
    // (so this cycle's cache.next_cmd_ready() is meaningful). Set at the
    // bottom of evaluate when we stage; reset at the top of evaluate after
    // we read the ack. Cross-cycle durable — read at top of next evaluate.
    Reg<bool> cmd_in_flight_;

    // Back-pointer to the cross-stage addr-gen FIFO owned by TimingModel.
    // evaluate() calls stage_pop() directly; the pop applies at the ungated
    // cross-stage commit pass. nullptr-tolerant for unit tests.
    RegFifo<AddrGenFIFOEntry>* addr_gen_fifo_ = nullptr;  // back-pointer: the FIFO itself is enrolled and committed at the TimingModel-owned cross-stage commit pass.
};

} // namespace gpu_sim
