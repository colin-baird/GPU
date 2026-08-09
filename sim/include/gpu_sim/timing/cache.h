#pragma once

#include "gpu_sim/types.h"
#include "gpu_sim/timing/mshr.h"
#include "gpu_sim/timing/memory_interface.h"
#include "gpu_sim/timing/execution_unit.h"
#include "gpu_sim/timing/load_gather_buffer.h"
#include "gpu_sim/timing/reg.h"
#include "gpu_sim/stats.h"
#include <vector>
#include <deque>
#include <optional>

namespace gpu_sim {

struct CacheTag {
    bool valid = false;
    uint32_t tag = 0;
    // The "chain pin": set when a primary fill installs a line and has a
    // non-empty dependent chain; cleared when the last secondary drains. It is
    // the design's only pin reason — a different-tag miss into a pinned set
    // stalls LINE_PINNED, and a fill that would evict one is deferred.
    bool pinned = false;
};

struct PendingCacheFill {
    bool valid = false;
    MemoryResponse response{};
};

// Structural reasons a cache command cannot make progress. Ordering rule
// (used by next_cmd_stall_reason()): report the deepest resource first —
// MSHR_FULL > WRITE_BUFFER_FULL > LINE_PINNED > PORT_BUSY > NONE. The first
// three are multi-cycle exhaustion of a queue or a residency lock and are
// what an operator needs to see; PORT_BUSY is the transient
// at-most-`WARP_SIZE / line_port_beat_lanes`-cycle occupancy of the
// lane<->line network and is reported only when nothing deeper is blocking.
// READ_SCREENED is per-address (a load miss held behind an overlapping
// buffered write-through, §5.3.2's read-ordering screen), so it is never
// returned by the pure-state accessor — it surfaces only through the
// in-evaluate stall wire when process_load refuses the command.
enum class CacheStallReason : uint8_t {
    NONE,
    MSHR_FULL,
    WRITE_BUFFER_FULL,
    LINE_PINNED,
    READ_SCREENED,
    PORT_BUSY
};

// Which way data crosses the lane/line boundary on the shared network.
enum class LinePortDirection : uint8_t {
    // line -> lane: hit extraction, fill extraction, secondary-load drain.
    GATHER,
    // lane -> line: store compose on a hit, on a write-around store miss, and
    // on a secondary-store drain.
    SCATTER
};

// The operation the lane<->line network is serving, latched at grant and
// applied at its final beat. Only carried when an operation spans more than
// one cycle; a single-beat grant applies straight from the caller's operands
// and never latches a record.
struct LinePortOperation {
    bool valid = false;
    LinePortDirection direction = LinePortDirection::GATHER;
    // GATHER payload: the target warp's gather buffer and the lane values.
    uint32_t warp_id = 0;
    uint32_t lane_mask = 0;
    std::array<uint32_t, WARP_SIZE> values{};
    LoadGatherBufferFile::GatherWriteSource source =
        LoadGatherBufferFile::GatherWriteSource::HIT;
    // SCATTER payload: the composed line pushed into the write buffer.
    uint32_t line_addr = 0;
};

struct CacheMissTraceEvent {
    bool valid = false;
    uint32_t warp_id = 0;
    uint32_t line_addr = 0;
    bool is_store = false;
    uint32_t pc = 0;
    uint32_t raw_instruction = 0;
    // True when this miss was allocated as a secondary MSHR (same-line merge).
    bool merged_secondary = false;
};

struct CacheFillTraceEvent {
    bool valid = false;
    uint32_t warp_id = 0;
    uint32_t line_addr = 0;
    bool is_store = false;
    uint32_t pc = 0;
    uint32_t raw_instruction = 0;
    // Length of the dependent chain (primary + secondaries) at fill time.
    uint32_t chain_length_at_fill = 0;
    // True when complete_fill deferred because the target set was pinned by a
    // different line. The fill stays in pending_fill_ and is retried next cycle.
    bool deferred = false;
};

struct CacheSecondaryDrainTraceEvent {
    bool valid = false;
    uint32_t warp_id = 0;
    uint32_t line_addr = 0;
    bool is_store = false;
    uint32_t pc = 0;
    uint32_t raw_instruction = 0;
};

struct CachePinStallTraceEvent {
    bool valid = false;
    uint32_t warp_id = 0;
    uint32_t requested_line_addr = 0;
    uint32_t pinned_line_addr = 0;
    bool is_store = false;
};

// REGISTERED forward command path between coalescing and cache.
struct LoadCommand {
    bool valid = false;
    uint32_t addr = 0;
    uint32_t warp_id = 0;
    uint32_t lane_mask = 0;
    std::array<uint32_t, WARP_SIZE> results{};
    uint64_t issue_cycle = 0;
    uint32_t pc = 0;
    uint32_t raw_instruction = 0;
    // Beats this request occupies the lane<->line network, computed by the
    // coalescer at staging (the per-lane addresses live only there). 0 means
    // "charge the unconditional default" (WARP_SIZE / line_port_beat_lanes);
    // nonzero only under the banked charge (SimConfig::l1_banked_line_port),
    // where it is the request's minimum bank-group packing, in [1, 7].
    uint8_t port_beat_cost = 0;
};

struct StoreCommand {
    bool valid = false;
    uint32_t line_addr = 0;
    uint32_t warp_id = 0;
    uint64_t issue_cycle = 0;
    uint32_t pc = 0;
    uint32_t raw_instruction = 0;
    // Same contract as LoadCommand::port_beat_cost (the compose direction).
    uint8_t port_beat_cost = 0;
};

class L1Cache : public RegisteredStage {
public:
    // `line_port_beat_lanes` is the width of the shared lane<->line network
    // (SimConfig::line_port_beat_lanes, spec §5.3.1 *Port model*); it must
    // divide WARP_SIZE. The default WARP_SIZE gives one beat per operation.
    L1Cache(uint32_t cache_size, uint32_t line_size, uint32_t num_mshrs,
            uint32_t write_buffer_depth,
            ExternalMemoryInterface& mem_if,
            LoadGatherBufferFile& gather_file, Stats& stats,
            uint32_t line_port_beat_lanes = WARP_SIZE);

    // Direct synchronous API. Used by tests and called internally by
    // L1Cache::evaluate to process the REGISTERED current load/store cmd
    // slots. Returns true when the request was accepted; tests rely on this
    // bool.
    // The trailing `port_beat_cost` on both is the lane<->line beat charge
    // carried from the coalescer: 0 (the default, and the only value staged
    // when SimConfig::l1_banked_line_port is off) charges the unconditional
    // WARP_SIZE / line_port_beat_lanes beats; a nonzero value is the banked
    // request's minimum bank-group packing and is charged verbatim.
    bool process_load(uint32_t addr, uint32_t warp_id, uint32_t lane_mask,
                      const std::array<uint32_t, WARP_SIZE>& results,
                      uint64_t issue_cycle, uint32_t pc, uint32_t raw_instruction,
                      uint8_t port_beat_cost = 0);
    bool process_store(uint32_t line_addr, uint32_t warp_id, uint64_t issue_cycle,
                       uint32_t pc, uint32_t raw_instruction,
                       uint8_t port_beat_cost = 0);

    // REGISTERED command setters. Coalescing writes the staged slot;
    // commit() flips it into the committed slot; evaluate() processes the
    // cmd this cycle and unconditionally clears it (cache is memoryless —
    // no retry state). Whether processing succeeded is exposed via
    // next_cmd_ready(); on failure (port lost to FILL/secondary, MSHR
    // full, pin/wb conflict) the cmd is dropped and coalescing must
    // re-stage from its own retry state (current_entry_/residual_mask_).
    void set_next_load_cmd(uint32_t addr, uint32_t warp_id, uint32_t lane_mask,
                           const std::array<uint32_t, WARP_SIZE>& results,
                           uint64_t issue_cycle, uint32_t pc, uint32_t raw_instruction,
                           uint8_t port_beat_cost = 0);
    void set_next_store_cmd(uint32_t line_addr, uint32_t warp_id, uint64_t issue_cycle,
                            uint32_t pc, uint32_t raw_instruction,
                            uint8_t port_beat_cost = 0);

    // Consumer-side ready signal. True iff this cycle's cache.evaluate
    // processed (and accepted) a cmd from the committed slot. Tick order
    // has cache.evaluate before coalescing.evaluate so the producer reads
    // ready combinationally after cache has set it. The throughput
    // guarantee "1 cmd/cycle when ready" is enforced by an assert in
    // evaluate. Backed by Wire<bool> — one-line forwarder.
    bool next_cmd_ready() const { return next_cmd_ready_.value(); }

    // Generic resource-exhaustion accessor for trace classification only.
    // Returns the structural reason the LDST FIFO head warp is waiting on
    // the cache (MSHR_FULL / WRITE_BUFFER_FULL / LINE_PINNED / PORT_BUSY)
    // regardless of any specific in-flight cmd. NONE when no resources are
    // exhausted. Order: MSHR_FULL > WRITE_BUFFER_FULL > LINE_PINNED >
    // PORT_BUSY > NONE (see the CacheStallReason ordering rule above).
    CacheStallReason next_cmd_stall_reason() const;

    // Handle one pending memory response (MSHR fill) per cycle. A fill
    // deposits the primary load's lane data into the owning warp's gather
    // buffer and installs the tag; chained secondaries drain on later cycles.
    void handle_responses();

    // Drain write buffer
    void drain_write_buffer();

    void evaluate();
    void commit();
    void reset();

    // Cache external boundary: each accessor declares its discipline class.
    // See resources/timing_discipline.md.
    //
    // COMBINATIONAL same-tick (single-slot, direct mutation, reset at top
    // of evaluate). Coalescing reads next_stalled() / next_stall_reason()
    // during its own evaluate, after cache.evaluate has already produced
    // this cycle's stall outcome. Models a same-cycle backpressure handshake
    // where the cache's stall signal is combinationally driven from
    // registered tag / write-buffer / pending_fill state. Backed by
    // Wire<bool> / Wire<CacheStallReason> — one-line forwarders to
    // wire_.value().
    bool next_stalled() const { return stalled_.value(); }
    CacheStallReason next_stall_reason() const { return stall_reason_.value(); }
    //
    // REGISTERED (next/current pair flipped by commit()). Trace recording
    // runs at end-of-tick after cache.commit(); reads return committed
    // state. pending_fill_ also persists across cycles as a deferred-fill
    // carrier.
    bool is_idle() const;
    uint32_t active_mshr_count() const;
    std::vector<uint32_t> active_mshr_warps() const;
    size_t write_buffer_size() const { return write_buffer_.current_size(); }
    const PendingCacheFill& current_pending_fill() const { return pending_fill_.current(); }
    const MSHRFile& mshrs() const { return mshrs_; }
    const CacheMissTraceEvent& current_last_miss_event() const { return last_miss_event_.current(); }
    const CacheFillTraceEvent& current_last_fill_event() const { return last_fill_event_.current(); }
    const CacheSecondaryDrainTraceEvent& current_last_drain_event() const { return last_drain_event_.current(); }
    const CachePinStallTraceEvent& current_last_pin_stall_event() const { return last_pin_stall_event_.current(); }
    uint32_t pinned_line_count() const;
    uint32_t secondary_mshr_count() const;

private:
    bool complete_fill(const MemoryResponse& resp);
    void drain_secondary_chain_head();
    uint32_t get_set(uint32_t addr) const;
    uint32_t get_tag(uint32_t addr) const;
    uint32_t get_line_addr(uint32_t addr) const;
    bool any_pinned_tag() const;
    // Read-ordering screen (spec §5.3.2): true when `line_addr` matches any
    // entry still resident in the write buffer, which makes an external read
    // of that line ineligible for submission this cycle (the matching write
    // drains first). Models the simple hardware — a per-entry line-address
    // equality against the depth-`write_buffer_depth_` buffer. Reads the
    // REGISTERED committed FIFO.
    bool write_buffer_holds_line(uint32_t line_addr) const;
    // Single, fallible wrapper for all write-buffer enqueues. The write
    // buffer has one enqueue port per cycle: the first caller claims it and
    // stages the push (applied at commit()), returning true; a later caller
    // this cycle finds the port claimed and returns false without staging
    // anything. Callers must confirm write-buffer depth admission before
    // invoking it, and must perform any tag install / MSHR free / pin clear
    // only on a true return.
    bool queue_write_through(uint32_t line_addr);

    // ── Shared lane<->line network (spec §5.3.1 *Port model*) ──────────────
    // One beat-serialized resource shared by both directions. An operation
    // holds it for its granted beat count — `line_port_beats_per_op_`
    // consecutive cycles under the unconditional charge, or the request's
    // bank-group packing under the banked charge — and the architectural
    // application — the gather-buffer write for a GATHER, the write-buffer
    // enqueue for a SCATTER — lands on the final beat, keeping §5.2.1's
    // atomic-at-extraction-completion contract.
    //
    // True when the network can accept a new operation: it owes no beats
    // from an earlier grant (committed countdown), no operation granted this
    // cycle is holding it past the cycle boundary (staged countdown), and no
    // single-beat banked operation has consumed this cycle
    // (line_port_cycle_claimed_). At the degenerate one-beat configuration
    // (line_port_beat_lanes == WARP_SIZE) neither the staged countdown nor
    // the cycle claim is ever armed and this is a constant true — every
    // grant site then behaves as a plain single-cycle port whose only
    // arbitration is the per-direction claim inside try_write() /
    // queue_write_through().
    bool line_port_free() const;
    // Resolve a command-carried beat cost to the count a grant charges: 0 is
    // the unconditional default (`line_port_beats_per_op_`); nonzero is the
    // banked request's own packing, charged verbatim.
    uint32_t resolve_port_beats(uint8_t port_beat_cost) const {
        return port_beat_cost == 0 ? line_port_beats_per_op_ : port_beat_cost;
    }
    // Grant the network to a line->lane extraction for `beats` cycles (every
    // site passes resolve_port_beats(...) or, for a fill, the fixed
    // whole-line `line_port_beats_per_op_`). Returns the gather-buffer
    // write's own result when the final beat is this cycle, true otherwise
    // (a multi-beat grant cannot fail: no other operation can reach an apply
    // port while the network is occupied). Callers must have confirmed
    // line_port_free().
    bool grant_line_port_gather(uint32_t warp_id, uint32_t lane_mask,
                                const std::array<uint32_t, WARP_SIZE>& values,
                                LoadGatherBufferFile::GatherWriteSource source,
                                uint32_t beats);
    // Grant the network to a lane->line compose. Same contract as the gather
    // form; the caller must have confirmed write-buffer admission first.
    bool grant_line_port_scatter(uint32_t line_addr, uint32_t beats);
    // Serve this cycle's beat of an in-flight operation, applying it when
    // this cycle is its final beat. Runs ahead of every grant site.
    void advance_line_port();

    uint32_t cache_size_;        // config
    uint32_t line_size_;         // config
    uint32_t num_sets_;          // config

    // REGISTERED tag array (Reg<std::vector<CacheTag>>; the whole vector is
    // one register). Readers in cycle T see tags_.current() (the value
    // latched at the start of T); fills write tags_.next_mut() and latch for
    // T+1. This retires the implicit write-first tag-array assumption.
    Reg<std::vector<CacheTag>> tags_;
    MSHRFile mshrs_;
    // REGISTERED, single-enqueue-port write-buffer FIFO
    // (RegFifo<uint32_t>). Mutated only by commit(): evaluate-phase reads
    // see the committed deque. RegFifo's claim_port()/port_claimed()
    // encodes the per-cycle first-writer-wins enqueue arbitration (modeled
    // on LoadGatherBufferFile's port-claim flag). stage_push() /
    // stage_pop() queue the <=1 staged enqueue and the staged drain;
    // commit() applies pop-then-push and clears the staging slots.
    RegFifo<uint32_t> write_buffer_;
    uint32_t write_buffer_depth_;     // config
    ExternalMemoryInterface& mem_if_; // config (back-pointer)
    LoadGatherBufferFile& gather_file_;  // config (back-pointer)
    Stats& stats_;                    // config (back-pointer)
    // COMBINATIONAL same-tick scratch: reset at top of evaluate(), written
    // by handle_responses / process_load / process_store / complete_fill,
    // observed mid-tick by CoalescingUnit::evaluate. No next/current pair —
    // coalescing reads this cycle's value to make a same-cycle bail
    // decision (single-cycle backpressure path; tags_/write_buffer_/
    // pending_fill_ all source from registered state). drive() asserts;
    // reset() de-asserts (default false / NONE). Not enrolled via
    // register_state (Wire is not a RegBase).
    Wire<bool> stalled_;
    Wire<CacheStallReason> stall_reason_;
    // COMBINATIONAL same-tick scratch: the set a successful (non-deferred)
    // complete_fill installed into this cycle, or -1 if none. Produced by
    // complete_fill, consumed later in the same tick by process_load /
    // process_store to reject a command racing the fill to the same set
    // (fill-conflict retry). Reset to -1 at the top of evaluate() and again
    // at commit(): its lifetime is exactly one tick, so it must not leak
    // past the tick boundary. The commit() reset is redundant in production
    // (evaluate()'s top-of-tick reset governs) but makes the field's
    // same-tick lifetime explicit for the direct-API test path.
    // Wire<int32_t> with a non-default value of -1 (reset() restores the
    // -1 default). Intra-class signal — no public accessor; readers
    // (process_load/process_store) read wire_.value() directly.
    Wire<int32_t> fill_installed_set_{-1};
    // REGISTERED deferred-fill carrier.
    Reg<PendingCacheFill> pending_fill_;
    // REGISTERED trace event slots — written next_mut() during evaluate,
    // flipped by commit, read post-commit by TimingModel::record_cycle_trace.
    Reg<CacheMissTraceEvent> last_miss_event_;
    Reg<CacheFillTraceEvent> last_fill_event_;
    Reg<CacheSecondaryDrainTraceEvent> last_drain_event_;
    Reg<CachePinStallTraceEvent> last_pin_stall_event_;
    // The shared gather-extract port (spec §5.3 — one line-to-gather-buffer
    // extraction per cycle) is arbitrated by `LoadGatherBufferFile` via a
    // single REGISTERED `next_port_claimed_` / `current_port_claimed_`
    // pair; the cache observes claim outcomes through `try_write()`'s bool
    // return. The FILL > secondary > HIT priority is encoded in tick order:
    // cache_->evaluate() runs at the top of the non-panic tick (FILL first
    // via handle_responses, secondary second via
    // drain_secondary_chain_head); coalescing_->evaluate() runs later in
    // the tick (HIT third).

    // REGISTERED forward command slots. Coalescing writes the staged slot
    // via set_next_load_cmd / set_next_store_cmd; commit() flips next →
    // current; evaluate() consumes the committed slot after
    // handle_responses + drain_secondary_chain_head (HIT slot in the
    // FILL > secondary > HIT priority ladder).
    //
    // Wrapped as PulseReg<T>. PulseReg::commit() resets next_ to T{} after
    // the flip, so a cycle on which coalescing does not stage a fresh
    // command latches T{} into current_ at the next commit — the
    // memoryless-consumer contract encoded in the type.
    PulseReg<LoadCommand> load_cmd_;
    PulseReg<StoreCommand> store_cmd_;
    // Consumer-side ready signal. Reset to false at top of evaluate; set
    // true by evaluate when a cmd from the committed slot was processed
    // and accepted. Read combinationally by coalescing later in the same
    // tick. COMBINATIONAL same-tick scratch wrapped as Wire<bool>; default
    // false; drive(true) on accepted cmd.
    Wire<bool> next_cmd_ready_;

    // REGISTERED occupancy countdown for the shared lane<->line network:
    // beats the in-flight operation still owes AFTER the current cycle. Zero
    // in the committed slot means the network is idle at the start of the
    // cycle; zero in the staged slot means no operation granted this cycle is
    // still holding it past the cycle boundary. A grant writes its beat
    // count minus one; each subsequent cycle decrements, and the decrement
    // that reaches zero is the final beat. Regrant is legal the cycle after
    // a final beat, so a stream of k-beat operations sustains exactly one
    // per k cycles with no bubble.
    Reg<uint8_t> line_port_beats_left_;
    // REGISTERED in-flight operation record, latched at a multi-beat grant
    // and consumed at that operation's final beat. A single-beat grant
    // applies in place and leaves this slot untouched.
    Reg<LinePortOperation> line_port_op_;
    // COMBINATIONAL same-tick scratch: set when a single-beat operation on a
    // genuinely beat-serialized network (a banked 1-beat grant — beats == 1
    // while line_port_beats_per_op_ > 1) applied this cycle. The network is
    // one physical resource serving one bank per cycle, so that cycle is
    // consumed and a second same-cycle grant in EITHER direction must be
    // refused; the staged countdown cannot encode this because a 1-beat
    // grant owes nothing past the cycle boundary. Never driven at the
    // degenerate one-beat configuration, where the two directions'
    // single-cycle apply ports are architecturally independent. Reset at the
    // top of evaluate() and at commit(), like fill_installed_set_.
    Wire<bool> line_port_cycle_claimed_;
    // Beats one lane<->line operation occupies the network under the
    // unconditional charge (and the cost a command-carried 0 resolves to):
    // WARP_SIZE / SimConfig::line_port_beat_lanes, asserted to divide
    // evenly. Also the fixed charge of every fill — a fill installs the
    // whole line, which the banked datapath streams at one bank-width group
    // per beat regardless of the primary's lane population.
    uint32_t line_port_beats_per_op_;  // config
};

} // namespace gpu_sim
