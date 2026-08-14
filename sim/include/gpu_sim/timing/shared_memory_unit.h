#pragma once

#include "gpu_sim/timing/execution_unit.h"
#include "gpu_sim/timing/ldst_unit.h"
#include "gpu_sim/timing/reg.h"
#include "gpu_sim/functional/memory.h"
#include "gpu_sim/stats.h"

namespace gpu_sim {

// Number of bank-cycles a warp's ACTIVE-lane word accesses require under an
// idealized bank-parallel drain (the legacy charge model, spec sec 5.7): the
// maximum (over banks) of the count of distinct word
// indices that map to that bank. For every served bank, residual lanes reading
// the SAME word as that bank's leader merge into the leader's access
// (broadcast); lanes whose bank is already claimed this cycle but whose word
// differs stay residual into the next cycle. The bank index is a field of the
// word, so same-word implies same-bank and the merge is never cross-bank.
// Inactive lanes (cleared in `active_mask`, §2.6) carry stale
// addresses and are excluded entirely -- they contribute no word and cannot
// inflate the conflict degree. This is the single source of truth for the
// bank-conflict-driven serialization cost -- shared by the SharedMemoryUnit
// per-warp drain, the conflict histogram, and any trace-level "conflict-free"
// flag, so the three cannot drift. Analog of unique_line_count() in
// coalescing_unit.h.
//
// `num_banks` must be a power of two and <= WARP_SIZE; the caller (the
// SharedMemoryUnit and config validation) enforces both. Word index is
// (byte_addr >> 2); bank index is word_idx & (num_banks - 1). `active_mask`
// defaults to all-ones so a uniform (non-divergent) caller is bit-identical
// to the pre-divergence behavior; it must be non-zero (the functional model
// guarantees active_mask != 0 for any executing instruction, §2.6).
uint32_t bank_conflict_degree(const std::array<uint32_t, WARP_SIZE>& addresses,
                              uint32_t num_banks,
                              uint32_t active_mask = 0xFFFFFFFFu);

// Classifies a warp's ACTIVE-lane word accesses by the lane->bank routing
// shape the phased scratchpad datapath would require (spec sec 5.7: lanes
// [p*banks, (p+1)*banks) are served on service cycle p, low phase first, so
// every clause is evaluated PER PHASE; num_banks == WARP_SIZE degenerates to
// one phase and the whole-warp reading). Peer of bank_conflict_degree() --
// same inputs, same active-lane exclusion -- and the single source of truth
// for the shared_mem_pattern_loads / shared_mem_pattern_stores histograms.
// Precedence: two same-phase lanes on one bank with different words ->
// CONFLICTED; one distinct word -> BROADCAST; some phase spans multiple bank
// rows -> MULTI_ROW; then with every phase row-uniform: same-phase duplicate
// words -> SEG_BROADCAST, bank(l) == (l ^ s) & (banks-1) for one constant s
// -> IDENTITY (s == 0) or XOR_PERM, anything else -> ROW_PERM.
Stats::SmemAccessPattern smem_access_pattern(
    const std::array<uint32_t, WARP_SIZE>& addresses, uint32_t num_banks,
    uint32_t active_mask = 0xFFFFFFFFu);

// True iff a warp's ACTIVE-lane word accesses are servable in
// WARP_SIZE / num_banks bank cycles -- one per lane phase, low phase first
// (spec sec 5.7) -- by the fixed bank->slot scratchpad datapath: each service
// cycle the banks share one row address and one phase's lanes reach them
// through a butterfly routing network whose per-bit control is either a
// constant XOR or a force-to-constant, with the SAME controls on every phase
// (one detector verdict per access). Peer of bank_conflict_degree() -- same
// inputs, same active-lane exclusion, same assertions -- and the predicate
// behind the fixed-mapping charge (SharedMemoryUnit's `fixed_mapping` mode)
// and the shared_mem_fixed_fast_accesses / shared_mem_fixed_slow_accesses
// counters.
//
// Routability test. Write bank(l) = word(l) & (num_banks - 1) and
// t(l) = bank(l) ^ (l & (num_banks - 1)) -- the butterfly control the lane
// would need. Bit k of the network is realizable iff, over the active lanes,
// either every t(l) agrees on bit k (XOR stage k passes one shared control
// bit) or every bank(l) agrees on bit k (stage k forces that bit to a
// constant). The mapping is routable iff every bit k in
// [0, log2(num_banks)) is realizable.
//
// Direction. A LOAD also requires each PHASE's active lanes to lie in one
// bank row -- the read side drives a single shared row address per service
// cycle, and different phases may name different rows. Per-phase row
// uniformity plus routability makes every phase conflict-free, so loads need
// no separate degree check. A STORE is fast iff the mapping is all-XOR
// bijective (t(l) agrees on every bit -- two lanes then share a bank iff
// their indices are congruent mod num_banks, i.e. iff they are in different
// phases, so no phase double-books a bank and rows are free, carried per
// lane by the write network) OR per-phase row-uniform (the load condition).
// Both arms make every phase conflict-free by construction. A force-bit
// mapping whose rows differ within a phase takes the word-serial path even
// when conflict-free: accepting it would require a collision-group row
// compare in the detector -- several times the logic and depth of the
// disagreement folds that decide every other clause -- for a shape no
// measured workload produces.
//
// num_banks == WARP_SIZE is one phase and the whole-warp reading. Accesses
// this predicate rejects fall to the word-serial slow path, costed by
// smem_distinct_word_count().
bool smem_fixed_mapping_fast_path(
    const std::array<uint32_t, WARP_SIZE>& addresses, uint32_t num_banks,
    uint32_t active_mask, bool is_load);

// Number of DISTINCT word indices (byte_addr >> 2) among a warp's ACTIVE
// lanes -- the cycle cost of the fixed bank->slot datapath's word-serial slow
// path, which serves one distinct word per cycle and merges same-word lanes
// by broadcast. Peer of bank_conflict_degree(): same active-lane exclusion
// and assertions. Ranges over [1, popcount(active_mask)].
uint32_t smem_distinct_word_count(
    const std::array<uint32_t, WARP_SIZE>& addresses, uint32_t num_banks,
    uint32_t active_mask = 0xFFFFFFFFu);

// Per-SM scratchpad backend. Pops one AddrGenFIFOEntry from the cross-stage
// shared_mem_fifo_ at a time, runs the bank-parallel residual-mask drain
// (cycles = max distinct words per bank, broadcast-aware) plus a fixed BRAM
// latency, then either presents a 32-lane gather-style load writeback to the
// WritebackArbiter (SHLD) or simply releases the slot (SHST). Models the
// CoalescingUnit's residual-mask loop pattern but keyed on bank instead of
// cache line.
//
// Single in-flight by design: the unit does not pop a second entry until the
// first's result is fully consumed by the arbiter (loads) or its occupancy
// countdown elapses (stores). This is the same hold-on-stall discipline used
// by the other execution units; one in-flight result register suffices
// because the functional model already computed the 32-lane result on
// SHLD execute, so there is no per-lane gather-buffer file to maintain.
class SharedMemoryUnit : public ExecutionUnit, public RegisteredStage {
public:
    // `dual_port` selects simple-dual-port (1R1W) banks (spec sec 5.7,
    // config shared_mem_dual_port): the tensor streamer's grant then covers
    // only the READ ports, so a SHST at the FIFO head drains on the write
    // ports concurrently with an active stream. Defaulted so existing call
    // sites model the default (dual-port) hardware.
    //
    // `fixed_mapping` selects the fixed bank->slot datapath charge (config
    // shared_mem_fixed_mapping, the architectural default): an access whose
    // lane->bank mapping the butterfly network can route
    // (smem_fixed_mapping_fast_path()) costs WARP_SIZE / num_banks bank
    // cycles -- one per lane phase, low phase first -- and anything else is
    // served word-serially at one distinct word per cycle
    // (smem_distinct_word_count()). False charges the legacy bank-conflict
    // degree instead, retained for A/B comparison. The two predicates are
    // pure and are counted either way, so a run with the flag clear still
    // reports the fast/slow split. The parameter default mirrors the config
    // default so unit tests constructing the unit directly get the
    // architectural model.
    SharedMemoryUnit(uint32_t num_banks, uint32_t bram_latency_cycles,
                     Stats& stats, bool dual_port = true,
                     bool fixed_mapping = true);

    bool current_busy() const override { return busy_.current(); }

    // REGISTERED committed read for the tensor streamer's grant
    // precondition (spec sec 5.7): true while an in-flight access occupies
    // the port(s) the streamer needs. Dual-port banks: only a load holds
    // the read ports, so an in-flight SHST does not delay stream start (a
    // drained SHLD result still held for the writeback arbiter keeps busy_
    // -- and thus the read ports -- reserved until consumed, matching the
    // single in-flight drain FSM). Single-port banks: any in-flight access
    // holds the sole read/write port, identical to current_busy().
    bool current_stream_port_busy() const {
        if (!dual_port_) return busy_.current();
        return busy_.current() && pending_entry_.current().trace.is_shared_load;
    }

    // REGISTERED committed read for the copy engine's WRITE-port grant
    // precondition (spec sec 5.7) -- the exact mirror of
    // current_stream_port_busy(). Dual-port banks: only a store mid-drain
    // holds the write ports, so an in-flight SHLD does not delay an engine
    // row write. Single-port banks: any in-flight access holds the sole
    // read/write port, identical to current_busy().
    bool current_write_port_busy() const {
        if (!dual_port_) return busy_.current();
        return busy_.current() && !pending_entry_.current().trace.is_shared_load;
    }

    void seed_next() override { seed_all(); }
    void evaluate() override;
    void commit() override;
    void reset() override;

    // Panic-flush hook (spec sec 4.8): clears the reserved-SHLD deadline on
    // any in-flight entry so its held result presents immediately during the
    // drain. The scheduler's flush resets the logical clock the deadline was
    // stamped in, so an uncleared deadline would hold the result (and the
    // unit's busy_) against a restarted clock for ~deadline cycles, stalling
    // the drain into its timeout. The entry itself is NOT dropped -- the
    // unit's in-flight access completes naturally during the drain, like the
    // tensor and copy engines' work (and unlike the flushed gather file).
    void flush();

    // REGISTERED unit->arbiter edge. A completed SHLD result is held in
    // result_buffer_ until the arbiter consumes it; consume_result() is a
    // pure read for the held buffer (same shape as the ALU/MUL/TLOOKUP fixed
    // units). SHST occupies cycles but never produces a writeback.
    bool current_has_result() const override;
    WritebackEntry consume_result() override;

    // The unit's writeback source-type. Returns LDST so the arbiter
    // classifies the SharedMemoryUnit alongside the load gather buffer file
    // for LDST-typed source arbitration. The arbiter's deterministic
    // single-winner pick across LDST sources covers the global gather +
    // shared-memory case.
    ExecUnit get_type() const override { return ExecUnit::LDST; }

    // Cross-stage shared-memory FIFO back-pointer. TimingModel hands a
    // pointer to its RegFifo<AddrGenFIFOEntry> shared_mem_fifo_ here at
    // construction. nullptr-tolerant for unit tests.
    void set_shared_mem_fifo(RegFifo<AddrGenFIFOEntry>* fifo) {
        shared_mem_fifo_ = fifo;
    }
    // Back-pointer to the producer LdStUnit. evaluate() reads the cross-stage
    // FIFO front through LdStUnit's REGISTERED accessor (current_shared_fifo_*),
    // mirroring CoalescingUnit's read of LdStUnit's global addr-gen FIFO
    // accessors -- so the AST signal-diagram extractor identifies the
    // LdStUnit -> SharedMemoryUnit cross-stage edge. nullptr-tolerant for
    // unit tests.
    void set_ldst_unit(LdStUnit* ldst) { ldst_ = ldst; }
    // Back-pointer to the tensor orchestrator's SMEM streamer (spec sec
    // 5.7). evaluate()'s idle-pop path reads current_smem_owned() (a
    // REGISTERED committed-state read) ORed with next_smem_acquire() (the
    // streamer's same-cycle COMBINATIONAL acquire wire — TensorUnit must
    // evaluate before this unit) before popping a new entry from
    // shared_mem_fifo_: while the streamer holds — or is acquiring — the
    // scratchpad read ports, this unit must not start draining a queued
    // SHLD. With dual-port (1R1W) banks a SHST at the FIFO head drains on
    // the independent write ports regardless of the grant; with single-port
    // banks the grant blocks both. An in-flight access already popped
    // continues draining regardless — the streamer waits for a read-port
    // occupant via the SharedMemoryUnit's own current_stream_port_busy()
    // read on its side of the handshake. nullptr-tolerant for unit tests
    // (no tensor unit wired => ownership is never held, matching prior
    // behavior exactly).
    void set_tensor_unit(const class TensorUnit* tensor_unit) {
        tensor_unit_ = tensor_unit;
    }
    // Back-pointer to the WarpScheduler, used ONLY to read its committed
    // logical (non-frozen) cycle counter -- the clock every reserved-SHLD
    // deadline is stamped in. Reading the stamping clock directly (rather
    // than running a unit-local twin) makes the deadline compare drift-proof
    // by construction. nullptr-tolerant for unit tests (no scheduler =>
    // deadlines never hold; entries carry deadline 0 there anyway).
    void set_scheduler(const class WarpScheduler* scheduler) {
        scheduler_ = scheduler;
    }

    // REGISTERED monotonic count of completion events -- a consumed SHLD
    // writeback, an x0-drop, a finished SHST. The scheduler's SHLD
    // reserved-writeback gate computes the shared-path in-flight population
    // as (smem_issued_total_ - this), the twin of the LDST/tensor FIFO
    // occupancy accounting.
    uint64_t current_completions_total() const {
        return completions_total_.current();
    }

    // Back-pointer to the asynchronous copy engine (spec sec 4.6.2, 5.7).
    // evaluate()'s idle-pop path reads current_smem_write_owned() (a
    // REGISTERED committed-state read) ORed with next_smem_write_acquire()
    // (the engine's same-cycle COMBINATIONAL acquire wire — CopyEngine must
    // evaluate before this unit) before popping a STORE from
    // shared_mem_fifo_: while the engine holds — or is acquiring — the
    // scratchpad write ports, this unit must not start draining a queued
    // SHST. SHLD pops are unaffected under dual-port (1R1W) banks; under
    // single-port banks the grant blocks the whole pop path. An in-flight
    // access already popped continues draining regardless — the engine waits
    // for a write-port occupant via this unit's own current_write_port_busy()
    // on its side of the handshake. nullptr-tolerant for unit tests (no copy
    // engine wired => the grant is never held, matching prior behavior
    // exactly).
    void set_copy_engine(const class CopyEngine* copy_engine) {
        copy_engine_ = copy_engine;
    }

    // Snapshot/trace accessors. The unit's current pending entry (the warp
    // being serviced) is exposed for trace classification; nullptr when idle.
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

    // Iterative carry-forward state. busy_ is true between pop and the cycle
    // result_buffer_.valid is consumed (loads) or cycles_remaining_ elapses
    // (stores). cycles_remaining_ holds the remaining drain cycles
    // (bram_latency + bank_conflict_degree; bram_latency + the fixed
    // bank->slot charge under fixed_mapping_). pending_entry_ records the
    // warp/decoded/trace metadata; result_buffer_ is populated for loads
    // when cycles_remaining_ reaches 0.
    Reg<bool> busy_;
    Reg<uint32_t> cycles_remaining_;
    Reg<AddrGenFIFOEntry> pending_entry_;
    Reg<WritebackEntry> result_buffer_;
    // Monotonic completion-event count (see current_completions_total()).
    // The reserved-SHLD deadline itself rides
    // pending_entry_.smem_wb_deadline (0 = unreserved) and is compared
    // against the scheduler's clock via scheduler_.
    Reg<uint64_t> completions_total_;

    // Per-cycle staged release wire driven by consume_result() when the
    // arbiter takes the load result; commit() reads .value() and applies the
    // release (clears result_buffer_, frees busy_). Mirrors the
    // LoadGatherBufferFile / DivideUnit "release/drain via backward wire"
    // pattern so consume_result() is a pure read.
    Wire<bool> next_release_;

    RegFifo<AddrGenFIFOEntry>* shared_mem_fifo_ = nullptr;  // back-pointer
    LdStUnit* ldst_ = nullptr;                              // back-pointer
    const class TensorUnit* tensor_unit_ = nullptr;         // back-pointer
    const class CopyEngine* copy_engine_ = nullptr;         // back-pointer
    const class WarpScheduler* scheduler_ = nullptr;        // back-pointer
};

} // namespace gpu_sim
