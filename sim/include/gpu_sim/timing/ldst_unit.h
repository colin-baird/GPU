#pragma once

#include "gpu_sim/timing/execution_unit.h"
#include "gpu_sim/timing/operand_collector.h"
#include "gpu_sim/timing/reg.h"
#include "gpu_sim/stats.h"
#include <deque>
#include <optional>

namespace gpu_sim {

class WritebackArbiter;

// Address-generation pipeline depths (§5.1): occupancy is BEATS + DRAIN, the
// accept cadence BEATS, and the meta record reaches the FIFO at A+BEATS+1.
constexpr uint32_t LSU_AGEN_DRAIN_CYCLES = 1;
// The meta record reaches the FIFO one cycle after the drain cycle.
constexpr uint32_t LSU_AGEN_META_PUSH_LAG_CYCLES = 1;

struct AddrGenFIFOEntry {
    bool valid = false;
    uint32_t warp_id = 0;
    uint8_t dest_reg = 0;
    bool is_load = false;
    bool is_store = false;
    TraceEvent trace;  // Contains addresses, store data, etc.
    uint64_t issue_cycle = 0;
    // SHLD reserved-writeback deadline in logical cycles, 0 = unreserved;
    // SharedMemoryUnit only classifies its completion against it (§4.3).
    uint64_t smem_wb_deadline = 0;
};

// The load/store address-generation unit (§5.1; rtl/core/lsu_agen.sv): a
// BEATS-cycle select walk, a drain rank and a push rank, pushing each entry to
// the global addr-gen FIFO or the shared-memory FIFO by its trace flag. The
// admission gate runs once before the walk, so the push is guaranteed-accept.
// Outside the writeback freeze (§4.7): only the dispatch-side accept is gated
// on the stall, so a held presentation is consumed once. Both FIFOs are owned,
// committed (ungated, after this commit) and reset by TimingModel. Every peer
// pointer may be null; a null FIFO reads empty.
class LdStUnit : public ExecutionUnit, public RegisteredStage {
public:
    // The three-argument form gives the shared FIFO the global depth.
    LdStUnit(uint32_t num_ldst_units, uint32_t fifo_depth,
             uint32_t shared_fifo_depth, Stats& stats);
    LdStUnit(uint32_t num_ldst_units, uint32_t fifo_depth, Stats& stats)
        : LdStUnit(num_ldst_units, fifo_depth, fifo_depth, stats) {}

    bool current_busy() const override { return busy_.current(); }
    void seed_next() override { seed_all(); }
    void evaluate() override;
    void commit() override;
    void reset() override;
    bool current_has_result() const override;
    WritebackEntry consume_result() override;
    ExecUnit get_type() const override { return ExecUnit::LDST; }

    void accept(const DispatchInput& input, uint64_t cycle);

    void set_operand_collector(class OperandCollector* opcoll) {
        opcoll_ = opcoll;
    }
    void set_writeback_arbiter(class WritebackArbiter* arbiter) {
        wb_arbiter_ = arbiter;
    }
    void set_sim_cycle(const uint64_t* cycle) { sim_cycle_ = cycle; }
    // back-pointer: the global addr-gen FIFO, shared with CoalescingUnit.
    void set_addr_gen_fifo(RegFifo<AddrGenFIFOEntry>* fifo) {
        addr_gen_fifo_ = fifo;
    }
    // The shared-memory FIFO, shared with SharedMemoryUnit; SHLD/SHST push here.
    void set_shared_mem_fifo(RegFifo<AddrGenFIFOEntry>* fifo) {
        shared_mem_fifo_ = fifo;
    }

    // REGISTERED reads of the global addr-gen FIFO. A null FIFO reads empty.
    bool current_fifo_empty() const {
        return addr_gen_fifo_ ? addr_gen_fifo_->current_empty() : true;
    }
    const AddrGenFIFOEntry& current_fifo_front() const {
        return addr_gen_fifo_->current_front();
    }
    bool busy() const { return busy_.current(); }
    // Walk cycles still owed; zero while held at the admission gate and once
    // the entry has moved to the drain rank.
    uint32_t current_cycles_remaining() const { return walk_left_.current(); }
    // An accepted operation is held at the admission gate, walk unstarted.
    bool current_gate_held() const {
        return busy_.current() && walk_left_.current() == 0;
    }
    // A finished entry is in the drain or push rank, held by neither the
    // select rank nor the FIFO; the drain checks must count it.
    bool current_push_pending() const {
        return push_slot_.current().valid || drain_slot_.current().valid;
    }
    std::optional<uint32_t> active_warp() const {
        if (!busy_.current()) return std::nullopt;
        return pending_entry_.current().warp_id;
    }
    const AddrGenFIFOEntry* pending_entry() const {
        return pending_entry_.current().valid ? &pending_entry_.current() : nullptr;
    }
    // The committed FIFO contents, for trace dumps.
    const std::deque<AddrGenFIFOEntry>& current_fifo_entries() const {
        return addr_gen_fifo_ ? addr_gen_fifo_->current() : empty_fifo_view_;
    }
    // Committed global FIFO size, for the scheduler's LDST gate (§4.3).
    uint32_t current_fifo_size() const {
        return addr_gen_fifo_
            ? static_cast<uint32_t>(addr_gen_fifo_->current_size())
            : 0u;
    }

    // The global FIFO's configured depth, the scheduler's issue ceiling.
    uint32_t current_fifo_capacity() const { return fifo_depth_; }

    // The same reads for the shared-memory FIFO.
    uint32_t current_shared_fifo_size() const {
        return shared_mem_fifo_
            ? static_cast<uint32_t>(shared_mem_fifo_->current_size())
            : 0u;
    }
    uint32_t current_shared_fifo_capacity() const { return shared_fifo_depth_; }

    bool current_shared_fifo_empty() const {
        return shared_mem_fifo_ ? shared_mem_fifo_->current_empty() : true;
    }
    const AddrGenFIFOEntry& current_shared_fifo_front() const {
        return shared_mem_fifo_->current_front();
    }

    // BEATS (§5.1): lane slices per walk, and beats per FIFO entry.
    uint32_t current_addr_gen_beats() const {
        return (WARP_SIZE + num_ldst_units_ - 1) / num_ldst_units_;
    }

    // The accept cadence, BEATS (§4.3, §5.1). accept() overwrites the select
    // rank, so the scheduler's LDST spacing must be at least this.
    uint32_t current_addr_gen_latency() const {
        return current_addr_gen_beats();
    }

    // Monotonic count of global FIFO meta pushes; the scheduler subtracts it
    // from its global issued count (§4.3). Shared pushes do not count.
    uint32_t current_fifo_total_pushes() const { return fifo_total_pushes_.current(); }

    // Global entries the RTL FIFO has opened at their first beat push (§5.1)
    // but not yet counted at their meta push. The window runs from A+3 (beat
    // 0 selected at A, added at A+1, on the push face at A+2) to the push
    // rank; each rank counts once its offset from A is at least 3.
    uint32_t current_fifo_entries_opening() const {
        constexpr uint32_t kOpenOffset = 3;
        const uint32_t beats = current_addr_gen_beats();
        const uint32_t drain_offset = beats - 1 + LSU_AGEN_DRAIN_CYCLES;
        const uint32_t push_offset = drain_offset + LSU_AGEN_META_PUSH_LAG_CYCLES;
        auto is_global = [](const AddrGenFIFOEntry& e) {
            return e.valid && !e.trace.is_shared_load && !e.trace.is_shared_store;
        };
        uint32_t n = 0;
        if (busy_.current() && is_global(pending_entry_.current()) &&
            walk_left_.current() > 0 && walk_left_.current() + kOpenOffset <= beats) {
            ++n;
        }
        if (drain_offset >= kOpenOffset && is_global(drain_slot_.current())) ++n;
        if (push_offset >= kOpenOffset && is_global(push_slot_.current())) ++n;
        return n;
    }

private:
    uint32_t num_ldst_units_;     // config
    uint32_t fifo_depth_;         // config (global-memory addr-gen FIFO)
    uint32_t shared_fifo_depth_;  // config (shared-memory FIFO)
    Stats& stats_;                // back-pointer

    // The select rank. The FIFOs are TimingModel's, reached by
    // back-pointer.
    Reg<bool> busy_;
    // Walk cycles still owed, armed when the admission gate passes; zero
    // under busy_ means held at the gate.
    Reg<uint32_t> walk_left_;
    Reg<AddrGenFIFOEntry> pending_entry_;
    // The drain rank: the add rank finishes the entry's last beat.
    Reg<AddrGenFIFOEntry> drain_slot_;
    // The push rank. It and the drain rank each count as an occupied FIFO
    // entry at the admission gate (§5.1).
    Reg<AddrGenFIFOEntry> push_slot_;
    RegFifo<AddrGenFIFOEntry>* addr_gen_fifo_ = nullptr;  // back-pointer
    RegFifo<AddrGenFIFOEntry>* shared_mem_fifo_ = nullptr;  // back-pointer
    // Returned by current_fifo_entries() when the FIFO pointer is null.
    const std::deque<AddrGenFIFOEntry> empty_fifo_view_{};  // config
    // Advances on the cycle a global push lands, so it moves with
    // current_fifo_size().
    Reg<uint32_t> fifo_total_pushes_;

    // Per-cycle flags folded into ldst_stats at commit().
    Wire<bool> busy_this_cycle_;
    Wire<bool> accepted_this_cycle_;
    // This cycle's registered writeback stall (§4.7); read only by the
    // dispatch-side accept gate.
    Wire<bool> frozen_this_cycle_;
    // evaluate() staged a global FIFO push this cycle.
    Wire<bool> push_staged_this_cycle_;

    OperandCollector* opcoll_ = nullptr;     // back-pointer
    WritebackArbiter* wb_arbiter_ = nullptr; // back-pointer
    const uint64_t* sim_cycle_ = nullptr;    // back-pointer
};

} // namespace gpu_sim
