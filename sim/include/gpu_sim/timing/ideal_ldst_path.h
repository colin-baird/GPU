#pragma once

#include "gpu_sim/timing/ldst_unit.h"
#include "gpu_sim/timing/execution_unit.h"
#include "gpu_sim/timing/load_gather_buffer.h"
#include "gpu_sim/stats.h"
#include <array>
#include <deque>
#include <optional>

namespace gpu_sim {

// One accepted warp memory op waiting out the modelled latency. `ready_cycle`
// is the first cycle its lane values may be deposited.
struct IdealLdstInFlight {
    uint64_t ready_cycle = 0;
    uint64_t issue_cycle = 0;
    uint32_t warp_id = 0;
    // The gather-buffer entry the op's claim armed (§5.2.1).
    uint32_t gather_entry = 0;
    uint32_t active_mask = 0xFFFFFFFFu;
    bool is_load = false;
    std::array<uint32_t, WARP_SIZE> values{};
};

// A sensitivity-study stand-in for the global memory path behind address
// generation (CoalescingUnit, L1Cache and the external-memory backend), with
// no hardware counterpart; selected by ideal_ldst_latency_cycles. It takes
// CoalescingUnit's place in the tick: it pops the addr-gen FIFO at most once
// per interval_cycles, and deposits a load's values into its claimed gather
// entry once latency_cycles have passed since AGEN accepted it. It keeps the
// per-warp gather-entry budget and a single deposit port, so the configured
// latency is a floor; Stats::ideal_ldst_latency_total / ideal_ldst_ops record
// the achieved mean. A store retires at its ready cycle and publishes no
// entry-retire event. The addr-gen FIFO is owned, committed and reset by
// TimingModel; the FIFO and cycle pointers tolerate null (no pop; cycle 0).
class IdealLdstPath : public RegisteredStage {
public:
    IdealLdstPath(LdStUnit& ldst, LoadGatherBufferFile& gather_file,
                  uint32_t latency_cycles, uint32_t interval_cycles,
                  Stats& stats);

    void seed_next() { seed_all(); }
    void evaluate();
    void commit();
    void reset();

    // No op is waiting out its latency; the FIFO is polled separately.
    bool is_idle() const { return in_flight_.current().empty(); }

    // Warp of the oldest op in flight, for the trace's memory-path view.
    std::optional<uint32_t> active_warp() const {
        if (in_flight_.current().empty()) return std::nullopt;
        return in_flight_.current().front().warp_id;
    }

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

    // Ops in flight, oldest first. ready_cycle is monotonic in accept order,
    // so only the front can be due.
    Reg<std::deque<IdealLdstInFlight>> in_flight_;
    // Earliest cycle another op may be accepted.
    Reg<uint64_t> next_accept_cycle_;

    RegFifo<AddrGenFIFOEntry>* addr_gen_fifo_ = nullptr;  // back-pointer
    const uint64_t* sim_cycle_ = nullptr;                 // back-pointer
};

} // namespace gpu_sim
