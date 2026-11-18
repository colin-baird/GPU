#pragma once

#include "gpu_sim/timing/execution_unit.h"
#include "gpu_sim/timing/ldst_unit.h"
#include "gpu_sim/timing/reg.h"
#include "gpu_sim/functional/memory.h"
#include "gpu_sim/stats.h"

namespace gpu_sim {

// Bank conflict degree of the lanes in `active_mask` (§5.7): over banks, the
// maximum count of distinct words (byte_addr >> 2) mapping to the bank, with
// bank = word & (num_banks - 1); same-word lanes merge by broadcast. In
// [1, popcount(active_mask)]. The legacy charge, and the conflict histogram's
// index. `num_banks` is a power of two <= WARP_SIZE; `active_mask` is non-zero
// (§2.6).
uint32_t bank_conflict_degree(const std::array<uint32_t, WARP_SIZE>& addresses,
                              uint32_t num_banks,
                              uint32_t active_mask = 0xFFFFFFFFu);

// Routing shape of the active lanes, per lane phase (§5.7), for the
// shared_mem_pattern_* histograms. Precedence: two same-phase lanes on one bank
// with different words -> CONFLICTED; one distinct word -> BROADCAST; a phase
// spanning bank rows -> MULTI_ROW; same-phase duplicate words -> SEG_BROADCAST;
// bank(l) == (l ^ s) & (banks-1) for one s -> IDENTITY (s == 0) or XOR_PERM;
// else ROW_PERM. Same preconditions as bank_conflict_degree().
Stats::SmemAccessPattern smem_access_pattern(
    const std::array<uint32_t, WARP_SIZE>& addresses, uint32_t num_banks,
    uint32_t active_mask = 0xFFFFFFFFu);

// The fixed bank->slot datapath's fast-path predicate (§5.7): the mapping is
// butterfly-routable (per bit, every t(l) = bank(l) ^ (l mod banks) agrees,
// or every bank(l) agrees) and, for a load, each phase lies in one bank row;
// for a store, each phase lies in one row or every t(l) is equal. A rejected
// access takes the word-serial path (smem_distinct_word_count()). Same
// preconditions as bank_conflict_degree().
bool smem_fixed_mapping_fast_path(
    const std::array<uint32_t, WARP_SIZE>& addresses, uint32_t num_banks,
    uint32_t active_mask, bool is_load);

// Distinct words among the active lanes, W in the word-serial path's cost
// (§5.7). In [1, popcount(active_mask)]; preconditions as above.
uint32_t smem_distinct_word_count(
    const std::array<uint32_t, WARP_SIZE>& addresses, uint32_t num_banks,
    uint32_t active_mask = 0xFFFFFFFFu);

// The scratchpad unit (§5.7; rtl/core/smem_unit.sv): one SHLD/SHST in
// flight, popped from shared_mem_fifo_ and occupying bram_latency + n cycles,
// with n one of §5.7's four service counts (or, with fixed_mapping off, the
// A/B-only conflict degree). A SHLD presents its functional-model result to
// the writeback arbiter until consumed (§5.7, loser-holds against the gather
// buffer); a SHST or an x0 SHLD frees the unit on completion. An entry pops
// no earlier than two cycles after its push (§5.7, FIFO admission). Exempt
// from the writeback-stall freeze (§5.7): its pop commits at TimingModel's
// ungated cross-stage pass, so a gated commit would lose the entry.
// TimingModel owns and resets the FIFO. evaluate() runs after TensorUnit and
// CopyEngine, whose acquire wires it reads. Every peer pointer may be null: an
// unwired FIFO reads empty; an unwired tensor unit or copy engine never holds its grant.
class SharedMemoryUnit : public ExecutionUnit, public RegisteredStage {
public:
    // `dual_port` and `fixed_mapping` take the
    // config keys shared_mem_dual_port and shared_mem_fixed_mapping (§5.7);
    // the defaults are the architectural model.
    SharedMemoryUnit(uint32_t num_banks, uint32_t bram_latency_cycles,
                     Stats& stats, bool dual_port = true,
                     bool fixed_mapping = true);

    bool current_busy() const override { return busy_.current(); }

    // The tensor streamer's grant waits on this (§5.7): an in-flight load
    // (held result included) under dual-port banks, any access under
    // single-port.
    bool current_stream_port_busy() const {
        if (!dual_port_) return busy_.current();
        return busy_.current() && pending_entry_.current().trace.is_shared_load;
    }

    // The copy engine's write-port grant waits on this (§5.7): an in-flight
    // store under dual-port banks, any access under single-port.
    bool current_write_port_busy() const {
        if (!dual_port_) return busy_.current();
        return busy_.current() && !pending_entry_.current().trace.is_shared_load;
    }

    void seed_next() override { seed_all(); }
    void evaluate() override;
    void commit() override;
    void reset() override;

    // REGISTERED unit->arbiter edge. consume_result() is a pure read that
    // stages the release; a reserved SHLD is never held for its slot (§4.3).
    bool current_has_result() const override;
    WritebackEntry consume_result() override;

    // The SIMT store path is quiescent (§5.7): nothing queued, no store in
    // service, no presented store record still landing. Read by the
    // scheduler's barrier release and its TMMA/TMEMLD RAW gate.
    bool current_store_path_quiescent() const;

    // LDST: the arbiter treats this unit as an LDST-typed source alongside the
    // gather buffer file.
    ExecUnit get_type() const override { return ExecUnit::LDST; }

    // The shared-memory FIFO; this unit stages its pops.
    void set_shared_mem_fifo(RegFifo<AddrGenFIFOEntry>* fifo) {
        shared_mem_fifo_ = fifo;
    }
    // The producer. FIFO reads go through its current_shared_fifo_* accessors
    // so the signal-diagram extractor sees the LdStUnit -> SharedMemoryUnit
    // edge; without it they read the FIFO directly.
    void set_ldst_unit(LdStUnit* ldst) { ldst_ = ldst; }
    // The tensor streamer, whose read-port grant withholds the idle pop
    // (§5.7).
    void set_tensor_unit(const class TensorUnit* tensor_unit) {
        tensor_unit_ = tensor_unit;
    }
    // Read only for its logical cycle, the clock of the smem_wb_reserved_*
    // counters; no decision depends on it.
    void set_scheduler(const class WarpScheduler* scheduler) {
        scheduler_ = scheduler;
    }

    // Monotonic count of completions (consumed SHLD, x0 drop, finished SHST);
    // the scheduler subtracts it from its shared-path issued count (§4.3).
    uint64_t current_completions_total() const {
        return completions_total_.current();
    }

    // The copy engine, whose write-port grant withholds the idle pop (§5.7).
    void set_copy_engine(const class CopyEngine* copy_engine) {
        copy_engine_ = copy_engine;
    }

    // Trace accessors; pending_entry() is nullptr when idle.
    const AddrGenFIFOEntry* pending_entry() const {
        return busy_.current() ? &pending_entry_.current() : nullptr;
    }
    bool busy() const { return busy_.current(); }
    uint32_t current_cycles_remaining() const {
        return cycles_remaining_.current();
    }
    std::optional<uint32_t> active_warp() const {
        if (!busy_.current()) return std::nullopt;
        return pending_entry_.current().warp_id;
    }

private:
    uint32_t num_banks_;            // config
    uint32_t bram_latency_cycles_;  // config
    bool dual_port_;                // config (shared_mem_dual_port)
    bool fixed_mapping_;            // config (shared_mem_fixed_mapping)
    Stats& stats_;                  // back-pointer

    // busy_ runs from the pop to the release of a load's result, or to the
    // end of the countdown otherwise. result_buffer_ fills when
    // cycles_remaining_ reaches 0.
    Reg<bool> busy_;
    Reg<uint32_t> cycles_remaining_;
    Reg<AddrGenFIFOEntry> pending_entry_;
    Reg<WritebackEntry> result_buffer_;
    Reg<uint64_t> completions_total_;
    // The committed head was already the head last cycle, so it may pop
    // (§5.7, FIFO admission). With one access in flight this matches a
    // per-slot ready bit set a cycle after each push.
    Reg<bool> head_armed_;
    // Cycles a finished store's last record is still landing after busy_
    // clears; armed to 1 at a store's completion.
    Reg<uint32_t> store_landing_;

    // Driven by consume_result(); commit() applies the release.
    Wire<bool> next_release_;

    // Committed emptiness of the shared-memory FIFO; an unwired FIFO is empty.
    bool fifo_committed_empty() const;
    void finish_service();
    bool pop_blocked(const AddrGenFIFOEntry& front,
                     bool streamer_holds_read_ports);
    void start_service(const AddrGenFIFOEntry& front,
                       bool streamer_holds_read_ports);
    void count_pop(const AddrGenFIFOEntry& front, uint32_t degree,
                   bool fixed_fast, uint32_t fixed_slow_words,
                   bool streamer_holds_read_ports);

    RegFifo<AddrGenFIFOEntry>* shared_mem_fifo_ = nullptr;  // back-pointer
    LdStUnit* ldst_ = nullptr;                              // back-pointer
    const class TensorUnit* tensor_unit_ = nullptr;         // back-pointer
    const class CopyEngine* copy_engine_ = nullptr;         // back-pointer
    const class WarpScheduler* scheduler_ = nullptr;        // back-pointer
};

} // namespace gpu_sim
