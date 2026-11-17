#pragma once

#include "gpu_sim/types.h"
#include "gpu_sim/timing/mshr.h"
#include "gpu_sim/timing/memory_interface.h"
#include "gpu_sim/timing/execution_unit.h"
#include "gpu_sim/timing/load_gather_buffer.h"
#include "gpu_sim/timing/reg.h"
#include "gpu_sim/stats.h"
#include <algorithm>
#include <vector>
#include <deque>
#include <optional>

namespace gpu_sim {

struct CacheTag {
    bool valid = false;
    uint32_t tag = 0;
    // The chain pin: set at a fill's install grant, cleared by the release of the
    // chain's last member. A different-tag miss into a pinned set stalls LINE_PINNED,
    // and a fill that would evict it is deferred (§5.3.1 *Line pinning*).
    bool pinned = false;
};

struct PendingCacheFill {
    bool valid = false;
    MemoryResponse response{};
    // Cycles still owed before the install bids for the network:
    // L1_FILL_ARBITRATION_CYCLES + L1_RANK_LATENCY_CYCLES from the cycle after B.
    uint32_t delay = 0;
    // Set once the install is granted. The fill FSM holds the slot until the
    // install completes, so no second response is taken before then.
    bool granted = false;
};

// Structural reasons a cache command cannot make progress, reported deepest first
// by next_cmd_stall_reason(): MSHR_FULL > WRITE_BUFFER_FULL > LINE_PINNED > PORT_BUSY.
// PORT_BUSY is the transient lane<->line occupancy or the client face's
// one-command-in-flight hold. The read-ordering screen holds a queued read in the
// transport, never a command, so it is not a stall reason (§5.3.2, §5.6.1).
enum class CacheStallReason : uint8_t {
    NONE,
    MSHR_FULL,
    WRITE_BUFFER_FULL,
    LINE_PINNED,
    PORT_BUSY
};

// Which way data crosses the lane/line boundary on the shared network.
enum class LinePortDirection : uint8_t {
    // line -> lane: hit extraction, primary/secondary drain replay.
    GATHER,
    // lane -> line: store compose (hit, written around, secondary drain) and a fill
    // install.
    SCATTER
};

// L1 controller pipeline depths. The schedule they encode is spec §5.3's controller
// schedule table, writing C for the cycle a client command is accepted, B for the
// cycle the fill FSM takes a fetched line, G for a lane<->line grant and N for the
// operation's beat count (resolve_port_beats).

// Accept to registered disposition: lookup at C, verdict at C+2, act at C+3.
constexpr uint32_t L1_ACT_LATENCY_CYCLES = 3;
// The array command rank between a won resource and the network's pins; a client
// act, a fill's defer verdict and a drain candidate all pay it.
constexpr uint32_t L1_RANK_LATENCY_CYCLES = 1;
// Earliest grant of a client command: G = C+4.
constexpr uint32_t L1_CLIENT_GRANT_LATENCY_CYCLES =
    L1_ACT_LATENCY_CYCLES + L1_RANK_LATENCY_CYCLES;
// The array answers every grant at G+N+3: a GATHER's lanes land and an install
// completes there.
constexpr uint32_t L1_ARRAY_RESULT_TRAIL_CYCLES = 3;
// A SCATTER's write-through record is the compose tap one rank behind the result,
// staged at G+N+4.
constexpr uint32_t L1_STORE_RECORD_TRAIL_CYCLES =
    L1_ARRAY_RESULT_TRAIL_CYCLES + 1;
// B to the fill's arbitration win: descriptor read B, line address B+1, pin-defer
// query B+2, verdict B+4. The rank puts the install on the pins at B+5.
constexpr uint32_t L1_FILL_ARBITRATION_CYCLES = 4;
// A drain replay is rank-loaded on its line's install-completion cycle and granted
// the cycle after.
constexpr uint32_t L1_REPLAY_RANK_CYCLES = L1_RANK_LATENCY_CYCLES;
// A reader of the row a writer is composing into is refused through the writer's
// last array write at G+N+2; the first same-row read grant is G+N+3.
constexpr uint32_t L1_ROW_TURNAROUND_TRAIL_CYCLES = 3;
// An MSHR release is presented one cycle after its drain's grant; the chain pin's
// clear rides it.
constexpr uint32_t L1_MSHR_RELEASE_LAG_CYCLES = 1;
// Accept-to-accept cadence of an allocate-only command: its outcome is registered
// off the C+3 allocate and lands at C+4, and the next command is accepted at C+5.
constexpr uint32_t L1_CLIENT_ALLOC_CADENCE_CYCLES = 5;
// A port-consuming command's outcome lands at G+1 and the producer re-presents at
// G+2, so the face recurs every L1_CLIENT_GRANT_LATENCY_CYCLES + 2 = 6 cycles; the
// port's own N-cycle regrant makes the sustained cadence max(6, N).
constexpr uint32_t L1_CLIENT_PORT_CADENCE_TRAIL_CYCLES = 2;
// Write-through record slots (§5.3.2's RTL note). A record holds a slot from its
// scatter's grant through the transport's accept, N+5 cycles; two slots sustain one
// record per ceil((N+5)/2) cycles, under the client cadence at every N. With both
// slots held a scatter is not granted and the cache reports WRITE_BUFFER_FULL.
constexpr uint32_t L1_WRITE_RECORD_SLOTS = 2;

// A granted lane<->line operation waiting out the data array's pipeline. Its effect
// lands, atomically, on the cycle `delay` reaches zero (§5.2.1).
struct LinePortApply {
    uint32_t delay = 0;
    LinePortDirection direction = LinePortDirection::GATHER;
    // GATHER payload: the target (warp, entry) gather buffer the request's tag
    // carried (§5.2.1), and the lane values.
    uint32_t warp_id = 0;
    uint32_t gather_entry = 0;
    uint32_t lane_mask = 0;
    std::array<uint32_t, WARP_SIZE> values{};
    LoadGatherBufferFile::GatherWriteSource source =
        LoadGatherBufferFile::GatherWriteSource::HIT;
    // SCATTER: true for every store compose, whose record is staged into the write
    // buffer for `line_addr`; false for a fill install.
    bool push_write_through = false;
    uint32_t line_addr = 0;
    // A fill install carries no lane data: on completion it installs the tag and
    // makes its primary drain-eligible.
    bool tag_install = false;
    uint32_t set = 0;
    uint32_t tag = 0;
    uint32_t primary_index = 0;
};

// A client command between its registered disposition and its grant. At most one is
// in flight: the client face holds the next command until this one's outcome retires.
struct ClientAct {
    bool valid = false;
    // Cycles still owed before the act may bid for the network.
    uint32_t delay = 0;
    LinePortDirection direction = LinePortDirection::GATHER;
    uint32_t beats = 0;
    uint32_t set = 0;
    uint32_t warp_id = 0;
    // GATHER only: the gather-buffer entry the command's tag named.
    uint32_t gather_entry = 0;
    uint32_t lane_mask = 0;
    std::array<uint32_t, WARP_SIZE> values{};
    uint32_t line_addr = 0;
    // Cycles the client face stays busy AFTER this act's grant.
    uint32_t post_grant_hold = 0;
    // Carried for the outcome publication only.
    bool is_store = false;
    uint64_t issue_cycle = 0;
};

// An MSHR release presented one cycle after its drain's grant; `clear_pin` is set
// when the drain retired the chain's last member.
struct PendingMSHRRelease {
    bool valid = false;
    uint32_t index = 0;
    bool clear_pin = false;
    uint32_t set = 0;
    uint32_t line_addr = 0;
};

// A miss disposition between its verdict and the C+3 allocate (primary, secondary;
// a written-around store never allocates).
struct PendingMissAlloc {
    bool valid = false;
    uint32_t delay = 0;
    MSHREntry entry{};
    // The fork the verdict took. The chain tail is re-read from the live file at
    // the allocate (commit_miss_alloc), because a resident chain can drain first.
    bool merged_secondary = false;
};

// What the cache did with an accepted attempt, published on its outcome cycle
// (spec §5.3, the registered response channel).
enum class CacheAttemptDisposition : uint8_t {
    NONE,
    // The MSHR file allocated for this command (a load miss, or a store
    // chaining onto an in-flight fill). It consumed no lane<->line grant.
    ALLOCATED,
    // The command won the lane<->line network: a hit's gather, a store hit's
    // compose, or a written-around store miss's compose-only pass.
    GRANTED
};

struct CacheAttemptOutcome {
    bool valid = false;
    CacheAttemptDisposition disposition = CacheAttemptDisposition::NONE;
    uint32_t warp_id = 0;
    bool is_store = false;
    // The command's own issue cycle, so a consumer can match the outcome to the
    // attempt it presented.
    uint64_t issue_cycle = 0;
};

// A queued external read waiting on the transport's read-ordering screen.
struct PendingExternalRead {
    uint32_t line_addr = 0;
    uint32_t mshr_index = 0;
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
    // True when the install was deferred because a different line pins the target
    // set; the fill stays in pending_fill_ and retries next cycle.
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
    // The gather-buffer entry the coalescing unit claimed for this load: the low
    // half of §5.2's opaque tag, echoed uninterpreted on the gather write (§5.2.1).
    uint32_t gather_entry = 0;
    uint32_t lane_mask = 0;
    std::array<uint32_t, WARP_SIZE> results{};
    uint64_t issue_cycle = 0;
    uint32_t pc = 0;
    uint32_t raw_instruction = 0;
    // The request's bank packing, computed by the coalescer at staging: 0 when
    // SimConfig::l1_banked_line_port is off, else the raw beat count ([4, 16] under
    // the phased walk, [1, 7] under the dynamic scheme). The grant charges
    // resolve_port_beats() of it.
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

// The L1 data cache controller (spec §5.3, §5.3.1, §5.3.2; RTL `rtl/core/lsu_l1.sv`):
// tag array, MSHR chains, the shared lane<->line network, the write-through record
// slots and the transport's read-ordering screen, on §5.3's controller schedule.
// evaluate() seeds its own registers in place (there is no seed_next()) and drives
// the MSHR file's seed_next(); commit() flips every register and the MSHR file. Each
// Wire is reset in evaluate() before it is driven. FILL > secondary drain > HIT is
// applied at the array command rank's load and never re-decided.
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

    // Present one command directly; evaluate() calls these on the committed slots
    // and tests call them as a synchronous API. Returns true when the command is
    // accepted. `port_beat_cost` is as LoadCommand::port_beat_cost.
    bool process_load(uint32_t addr, uint32_t warp_id, uint32_t lane_mask,
                      const std::array<uint32_t, WARP_SIZE>& results,
                      uint64_t issue_cycle, uint32_t pc, uint32_t raw_instruction,
                      uint8_t port_beat_cost = 0, uint32_t gather_entry = 0);
    bool process_store(uint32_t line_addr, uint32_t warp_id, uint64_t issue_cycle,
                       uint32_t pc, uint32_t raw_instruction,
                       uint8_t port_beat_cost = 0);

    // REGISTERED command setters. The slot is a PulseReg: a command the cache
    // refuses is dropped, and coalescing re-stages it from its own slot
    // (CoalescingUnit's senior CoalSlot).
    void set_next_load_cmd(uint32_t addr, uint32_t warp_id, uint32_t lane_mask,
                           const std::array<uint32_t, WARP_SIZE>& results,
                           uint64_t issue_cycle, uint32_t pc, uint32_t raw_instruction,
                           uint8_t port_beat_cost = 0, uint32_t gather_entry = 0);
    void set_next_store_cmd(uint32_t line_addr, uint32_t warp_id, uint64_t issue_cycle,
                            uint32_t pc, uint32_t raw_instruction,
                            uint8_t port_beat_cost = 0);

    // COMBINATIONAL: true iff this cycle's evaluate() accepted the committed
    // command. Coalescing evaluates after the cache and reads it the same tick.
    bool next_cmd_ready() const { return next_cmd_ready_.value(); }

    // REGISTERED: what the cache did with an accepted attempt, valid for one cycle
    // on its outcome cycle (spec §5.3, the registered response channel). ALLOCATED
    // lands at C+4, GRANTED at G+1.
    const CacheAttemptOutcome& current_attempt_outcome() const {
        return attempt_outcome_.current();
    }

    // Trace classification only: the deepest blocking resource, in
    // CacheStallReason order, whatever command is or is not presented.
    CacheStallReason next_cmd_stall_reason() const;

    // Retire one write completion and take at most one read fill per cycle into
    // the fill FSM; the install and the primary's replay follow on the network.
    void handle_responses();

    // Drain write buffer
    void drain_write_buffer();

    void evaluate();
    void commit();
    void reset();

    // External boundary; discipline classes per resources/timing_discipline.md.
    // COMBINATIONAL: this cycle's stall, read by coalescing after cache.evaluate().
    bool next_stalled() const { return stalled_.value(); }
    CacheStallReason next_stall_reason() const { return stall_reason_.value(); }
    //
    // REGISTERED: committed state, read by trace recording after commit().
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
    // Bid the taken fill's install for the network; on failure it retries next
    // cycle from `pending_fill_`.
    void grant_fill_install();
    void drain_chain_head();
    uint32_t get_set(uint32_t addr) const;
    uint32_t get_tag(uint32_t addr) const;
    uint32_t get_line_addr(uint32_t addr) const;
    bool any_pinned_tag() const;
    // Read-ordering screen (spec §5.3.2): true when `line_addr` matches a committed
    // write-buffer entry or the record staged this cycle.
    bool write_buffer_holds_line(uint32_t line_addr) const;
    // The write buffer's single enqueue port: the first caller this cycle claims it
    // and stages the push; a later caller gets false and stages nothing. Callers
    // check depth admission first and act on side effects only on a true return.
    bool queue_write_through(uint32_t line_addr);
    // §5.3.2's record ledger: records reserved but not yet accepted by the
    // transport, counting one staged into the write buffer this cycle.
    uint32_t records_in_flight() const;
    // A SCATTER grant's admission: a free record slot (L1_WRITE_RECORD_SLOTS) and
    // write-buffer room for the record, which is how transport backpressure reaches
    // a store.
    bool write_record_admits() const;
    // Latch an accepted command's disposition into the one act slot.
    void accept_client_act(const ClientAct& act);
    // Cycles the client face stays busy after a port-consuming command's grant.
    uint32_t client_post_grant_hold() const;
    // Bid the in-flight act for the network; it re-bids every cycle until its
    // resource is won.
    void grant_client_act();
    // Act on the registered miss disposition: allocate the entry, link it onto
    // its chain, and publish a primary's external read.
    void commit_miss_alloc();
    // True while a miss disposition naming `line_addr` has not yet allocated; the
    // chain pin's clear is suppressed in that shadow (§5.3).
    bool miss_alloc_shadows_line(uint32_t line_addr) const;
    // True when another valid entry, or a not-yet-allocated miss disposition, holds
    // `line_addr`'s chain open at the release of entry `released`.
    bool chain_survives_release(uint32_t line_addr, uint32_t released) const;
    // §5.4's read hold: true while a write-through record for `line_addr` is still
    // inside the cache (reserved or composing) and so invisible to the
    // read-ordering screen. An allocate waits while this stands.
    bool record_blinds_read(uint32_t line_addr) const;
    // Publish an accepted attempt's outcome on its own RTL-true cycle.
    void publish_outcome(CacheAttemptDisposition disposition, uint32_t warp_id,
                         bool is_store, uint64_t issue_cycle);

    // The shared lane<->line network (spec §5.3.1 *Port model*): one beat-serialized
    // resource for both directions; an operation holds it for its granted beats.
    // True when no earlier grant owes a beat this cycle and no grant made earlier
    // this cycle owes one past it.
    bool line_port_free() const;
    // The row-qualified writer turnaround (§5.3): true while a reader of `set` must
    // wait out an in-flight writer to the same row.
    bool reader_blocked_by_writer(uint32_t set) const;
    // True while the client face's one command slot is occupied: an act or miss
    // disposition not yet retired, or the cadence hold after it.
    bool client_face_busy() const;
    // Enqueue a granted operation's deferred effect, due `beats` plus the array's
    // trail (GATHER, install) or the compose tap's (store record).
    void schedule_apply(LinePortApply apply, uint32_t beats);
    // Land every expired deferred effect. Runs ahead of every grant site and of
    // command processing, so a command racing a tag install sees it.
    void apply_line_port_results();
    // Present the release a drain staged one cycle ago: free the entry and,
    // when it retired the chain's last member, clear the set's chain pin.
    void retire_pending_release();
    // Step the transport's read-ordering screen: one warm-up cycle per read
    // head, then submit if the registered any-match verdict is clear.
    void step_external_reads();
    // The beats a grant charges: max(`line_port_beats_per_op_`, cost). The
    // whole-warp crossing is the floor in every mode, so bank packing only ever
    // adds beats.
    uint32_t resolve_port_beats(uint8_t port_beat_cost) const {
        return std::max(line_port_beats_per_op_,
                        static_cast<uint32_t>(port_beat_cost));
    }
    // Claim the network for `beats` cycles; a SCATTER also opens the row-turnaround
    // window on `set`. Callers have checked line_port_free() (and, for a reader,
    // reader_blocked_by_writer()).
    void claim_line_port(LinePortDirection direction, uint32_t set,
                         uint32_t beats);
    // Serve this cycle's beat of an in-flight operation and age the writer's
    // row-turnaround window. Runs ahead of every grant site.
    void advance_line_port();

    uint32_t cache_size_;        // config
    uint32_t line_size_;         // config
    uint32_t num_sets_;          // config

    // REGISTERED tag array; the whole vector is one register.
    Reg<std::vector<CacheTag>> tags_;
    MSHRFile mshrs_;
    // REGISTERED write buffer with one enqueue port per cycle (claim_port()).
    RegFifo<uint32_t> write_buffer_;
    uint32_t write_buffer_depth_;     // config
    ExternalMemoryInterface& mem_if_; // config (back-pointer)
    LoadGatherBufferFile& gather_file_;  // config (back-pointer)
    Stats& stats_;                    // config (back-pointer)
    // COMBINATIONAL: this cycle's command stall and its reason, driven by
    // process_load / process_store / grant_client_act / commit_miss_alloc.
    Wire<bool> stalled_;
    Wire<CacheStallReason> stall_reason_;
    // COMBINATIONAL: the set an install completed into this cycle, or -1; a command
    // to that set this cycle is refused (fill-conflict retry). Also reset in commit().
    Wire<int32_t> fill_installed_set_{-1};
    // COMBINATIONAL: the line of the record staged into the write buffer this cycle,
    // or -1. The read-ordering screen covers it (§5.3.2's RTL note).
    Wire<int64_t> staged_write_line_{-1};
    // COMBINATIONAL: the line whose chain-closing pin clear is presented this cycle,
    // or -1. A command for that line is refused and re-presented, since the
    // registered tag and MSHR file still show the departing chain; the RTL's form is
    // the `pin_clr_valid_q` term of `act_needs_alloc` in `rtl/core/lsu_l1.sv`.
    Wire<int64_t> pin_cleared_line_{-1};
    // COMBINATIONAL: a read head owns the wrapper face this cycle (it submitted, or
    // its verdict is still warming up); drain_write_buffer yields to it (§5.6).
    Wire<bool> read_holds_port_;
    // COMBINATIONAL: handle_responses took a fill this cycle (cycle B), so the
    // arbitration countdown starts next cycle.
    Wire<bool> fill_taken_;
    // REGISTERED fill FSM slot: valid from the cycle a response is taken until its
    // install completes.
    Reg<PendingCacheFill> pending_fill_;
    // REGISTERED trace event slots, read after commit by
    // TimingModel::record_cycle_trace.
    Reg<CacheMissTraceEvent> last_miss_event_;
    Reg<CacheFillTraceEvent> last_fill_event_;
    Reg<CacheSecondaryDrainTraceEvent> last_drain_event_;
    Reg<CachePinStallTraceEvent> last_pin_stall_event_;
    // The gather-extract port is guarded by `LoadGatherBufferFile`'s
    // `next_port_claimed_` Wire; the cache sees its outcome as `try_write()`'s return.

    // REGISTERED forward command slots, staged by set_next_load_cmd /
    // set_next_store_cmd. A PulseReg latches T{} when coalescing stages nothing,
    // so the cache keeps no command across cycles.
    PulseReg<LoadCommand> load_cmd_;
    PulseReg<StoreCommand> store_cmd_;
    // COMBINATIONAL: backs next_cmd_ready().
    Wire<bool> next_cmd_ready_;

    // REGISTERED: beats the in-flight operation still owes AFTER the current cycle;
    // a grant writes beats - 1. Regrant is legal the cycle after the final beat, so
    // k-beat operations sustain one per k cycles.
    Reg<uint8_t> line_port_beats_left_;
    // REGISTERED: granted operations still inside the array pipeline. Grants are at
    // least `line_port_beats_per_op_` apart and the trail is fixed, so they land in
    // grant order and never on the same cycle.
    Reg<std::deque<LinePortApply>> pending_applies_;
    // REGISTERED row-turnaround window: the row the in-flight writer is
    // composing into, and the cycles a reader of that row is still refused.
    Reg<uint32_t> writer_row_;
    Reg<uint8_t> writer_block_left_;
    // REGISTERED act slot for the one client command in flight, and the
    // cadence hold that outlives its grant.
    Reg<ClientAct> client_act_;
    Reg<uint8_t> client_hold_left_;
    // REGISTERED release slot: the MSHR index a drain retired one cycle ago,
    // presented now.
    Reg<PendingMSHRRelease> pending_release_;
    // REGISTERED miss disposition waiting out L1_ACT_LATENCY_CYCLES. At most one is
    // in flight, so the verdict's free-entry answer still holds at the allocate.
    Reg<PendingMissAlloc> miss_act_;
    // REGISTERED external-read queue and the read-ordering screen's verdict
    // (§5.3.2, §5.6.1). `read_screen_valid_` clears on every pop, so a verdict is
    // never applied to a head it was not computed for.
    Reg<std::deque<PendingExternalRead>> read_queue_;
    Reg<bool> read_screen_valid_;
    Reg<bool> read_screen_match_;
    // REGISTERED: backs current_attempt_outcome(); a PulseReg, since the outcome is
    // an event.
    PulseReg<CacheAttemptOutcome> attempt_outcome_;
    // Beats per operation under the unconditional charge, WARP_SIZE /
    // line_port_beat_lanes; also every fill install's fixed charge.
    uint32_t line_port_beats_per_op_;  // config
};

} // namespace gpu_sim
