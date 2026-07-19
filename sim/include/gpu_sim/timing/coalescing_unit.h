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

class CoalescingUnit : public RegisteredStage {
public:
    CoalescingUnit(LdStUnit& ldst, L1Cache& cache, LoadGatherBufferFile& gather_file,
                   uint32_t line_size, Stats& stats);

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
