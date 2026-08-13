#pragma once

#include "gpu_sim/timing/ldst_unit.h"
#include "gpu_sim/timing/execution_unit.h"
#include "gpu_sim/timing/load_gather_buffer.h"
#include "gpu_sim/stats.h"
#include <array>
#include <deque>
#include <optional>

namespace gpu_sim {

// One accepted warp memory op waiting out the modelled latency inside the
// idealized path. `ready_cycle` is the cycle its assembled lane values may be
// deposited into the gather buffer.
struct IdealLdstInFlight {
    uint64_t ready_cycle = 0;
    uint64_t issue_cycle = 0;
    uint32_t warp_id = 0;
    // The gather-buffer entry claimed for this op (§5.2.1), carried so the
    // deposit names the same row the claim armed.
    uint32_t gather_entry = 0;
    uint32_t active_mask = 0xFFFFFFFFu;
    bool is_load = false;
    std::array<uint32_t, WARP_SIZE> values{};
};

// Idealized replacement for the global memory pipeline behind address
// generation: a black box with a fixed acceptance interval and a fixed
// agen-entry-to-result latency, standing in for CoalescingUnit + L1Cache +
// MSHRs + the external-memory backend. It is a sensitivity-study instrument,
// not a design point — nothing here is claimed to be buildable, and the real
// path is what SimConfig selects unless ideal_ldst_latency_cycles is set.
//
// It occupies exactly CoalescingUnit's position in the tick sweep and speaks
// the same two interfaces, so everything on either side of it is unchanged:
//   - upstream, it pops the cross-stage addr-gen FIFO one entry at a time,
//     so AGEN occupancy, the FIFO's depth, and the scheduler's LDST issue
//     gate all still apply;
//   - downstream, a load claims the target warp's gather buffer and its
//     values are deposited with a single whole-mask write, so gather-buffer
//     completion, the writeback arbiter, and scoreboard release are the real
//     ones.
// Stores occupy an acceptance slot and then retire silently (the real path's
// stores are write-through with no writeback either). Shared-memory ops never
// reach here — the AGU routes them to the shared-memory FIFO — so the
// scratchpad path is untouched by the sweep, as is the copy engine, which
// talks to the external-memory backend directly.
//
// Two constraints of the real machine deliberately survive:
//   - a warp's gather-entry set as its load-parallelism budget (the gather
//     file's set-full gate), which is what makes the resident-warp count and
//     gather_entries together the latency-hiding budget;
//   - a single gather-buffer deposit port, so two results falling due on the
//     same cycle serialize.
// Both mean the achieved latency is a floor, not an identity; the achieved
// mean is recorded in Stats::ideal_ldst_latency_total / ideal_ldst_ops.
class IdealLdstPath : public RegisteredStage {
public:
    IdealLdstPath(LdStUnit& ldst, LoadGatherBufferFile& gather_file,
                  uint32_t latency_cycles, uint32_t interval_cycles,
                  Stats& stats);

    void seed_next() { seed_all(); }
    void evaluate();
    void commit();
    void reset();

    // Drain query, peer of CoalescingUnit::is_idle(): no op is waiting out
    // its latency. The addr-gen FIFO's own emptiness is polled separately by
    // TimingModel's drain checks.
    bool is_idle() const { return in_flight_.current().empty(); }

    // Warp of the oldest op still in the box, for the trace snapshot's
    // memory-path occupancy view.
    std::optional<uint32_t> active_warp() const {
        if (in_flight_.current().empty()) return std::nullopt;
        return in_flight_.current().front().warp_id;
    }

    // Cross-stage addr-gen FIFO back-pointer, same ownership convention as
    // CoalescingUnit's: the RegFifo lives on TimingModel and is committed in
    // its dedicated ungated cross-stage pass; this stage only stages pops.
    void set_addr_gen_fifo(RegFifo<AddrGenFIFOEntry>* fifo) {
        addr_gen_fifo_ = fifo;
    }
    void set_sim_cycle(const uint64_t* cycle) { sim_cycle_ = cycle; }

private:
    LdStUnit& ldst_;                    // back-pointer
    LoadGatherBufferFile& gather_file_; // back-pointer
    uint32_t latency_cycles_;           // config
    uint32_t interval_cycles_;          // config
    Stats& stats_;                      // back-pointer

    // Ops waiting out the modelled latency, oldest first. Acceptance is
    // interval-paced and the ready cycle is monotonic in the accept order, so
    // the deque is drained strictly from the front.
    Reg<std::deque<IdealLdstInFlight>> in_flight_;
    // Earliest cycle the box will accept another op. Set to (accept cycle +
    // interval_cycles_) on every acceptance; the acceptance test is
    // >= this value, so cycle 0 is acceptable from reset.
    Reg<uint64_t> next_accept_cycle_;

    RegFifo<AddrGenFIFOEntry>* addr_gen_fifo_ = nullptr;  // back-pointer: cross-stage FIFO owned and committed by TimingModel.
    const uint64_t* sim_cycle_ = nullptr;                 // back-pointer
};

} // namespace gpu_sim
