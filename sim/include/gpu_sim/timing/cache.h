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
    // The "chain pin": set when a primary fill installs a line and has a
    // non-empty dependent chain; cleared when the last secondary drains. It is
    // the design's only pin reason — a different-tag miss into a pinned set
    // stalls LINE_PINNED, and a fill that would evict one is deferred.
    bool pinned = false;
};

struct PendingCacheFill {
    bool valid = false;
    MemoryResponse response{};
    // Cycles still owed before the install may bid for the network: the fill
    // FSM's descriptor read, line-address rank and pin-defer verdict
    // (L1_FILL_ARBITRATION_CYCLES) plus the array command rank.
    uint32_t delay = 0;
    // Set once the install has been granted. The fill FSM holds the line
    // through the install, so a second response is not taken until this one's
    // install completes and clears the slot.
    bool granted = false;
};

// Structural reasons a cache command cannot make progress. Ordering rule
// (used by next_cmd_stall_reason()): report the deepest resource first —
// MSHR_FULL > WRITE_BUFFER_FULL > LINE_PINNED > PORT_BUSY > NONE. The first
// three are multi-cycle exhaustion of a queue or a residency lock and are
// what an operator needs to see; PORT_BUSY is the transient
// at-most-`WARP_SIZE / line_port_beat_lanes`-cycle occupancy of the
// lane<->line network plus the client face's own one-command-in-flight hold,
// and is reported only when nothing deeper is blocking. The read-ordering
// screen is not a command stall at all: it sits in the transport and holds a
// queued read, never the command that allocated it (§5.3.2, §5.6.1).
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
    // lane -> line: store compose on a hit, on a write-around store miss, on a
    // secondary-store drain, and the fill's install (a store whose data comes
    // from memory).
    SCATTER
};

// ── L1 controller pipeline depths (spec §5.3, §5.3.1) ───────────────────────
// Writing C for the cycle the cache accepts a client command, B for the cycle
// a fetched line becomes available to the fill FSM, G for a lane<->line grant,
// and N for the operation's own phased beat count (`resolve_port_beats`):
//
//   C   the tag lookup and the pin query are presented together
//   C+2 their verdicts publish and conjoin
//   C+3 the disposition is REGISTERED — the act stands
//   C+4 the act, having won the array command rank at C+3, stands on the
//       network's pins and is granted there if the network accepts
//
// Everything after a grant is the data array's own published schedule.

// The act stands three cycles after the command is accepted: query at C,
// verdict at C+2, disposition registered.
constexpr uint32_t L1_ACT_LATENCY_CYCLES = 3;
// The array command rank sits between the disposition and the network, so an
// act that wins its resource reaches the pins one cycle later. This is the one
// rank; it appears at a client act, at the fill's defer verdict, and at a
// drain's candidate alike.
constexpr uint32_t L1_RANK_LATENCY_CYCLES = 1;
// A grant's earliest cycle for a client command: C + 3 + 1.
constexpr uint32_t L1_CLIENT_GRANT_LATENCY_CYCLES =
    L1_ACT_LATENCY_CYCLES + L1_RANK_LATENCY_CYCLES;
// The array answers a grant at G+N+3 for every operation — the select stage,
// the bank output register, and the two fabric cuts between the banks and the
// lane-side pins. A GATHER's lanes land there and an install completes there.
constexpr uint32_t L1_ARRAY_RESULT_TRAIL_CYCLES = 3;
// The write-through record is the compose tap one rank behind that result, so
// a SCATTER's write-buffer entry is staged at G+N+4.
constexpr uint32_t L1_STORE_RECORD_TRAIL_CYCLES =
    L1_ARRAY_RESULT_TRAIL_CYCLES + 1;
// The fill FSM reads the MSHR descriptor at B, has the line address at B+1
// (the entry read costs a cycle), presents the pin-defer query at B+2, and its
// verdict lands on the tag array's own two-cycle schedule at B+4 — the cycle
// the fill wins arbitration. The rank then puts the install on the pins at B+5.
constexpr uint32_t L1_FILL_ARBITRATION_CYCLES = 4;
// A drain replay is rank-loaded on the cycle its line's install completes and
// granted the cycle after — the array's any-writer window opens on the
// completion cycle, so the replay lands one cycle inside it.
constexpr uint32_t L1_REPLAY_RANK_CYCLES = L1_RANK_LATENCY_CYCLES;
// A reader of the row a writer is composing into is refused for the writer's
// whole pipeline residence: its last array write is accepted at G+N+2, and the
// first same-row read grant lands the cycle after. Writer -> writer in either
// direction, writer -> different-row reader, and everything with no writer in
// flight keep the full one-operation-per-N cadence.
constexpr uint32_t L1_ROW_TURNAROUND_TRAIL_CYCLES = 3;
// An MSHR entry's release is presented one cycle after its drain's GRANT —
// the grant is where the array latches the operand record, so the metadata the
// release destroys has already been consumed. The chain pin rides the same
// release.
constexpr uint32_t L1_MSHR_RELEASE_LAG_CYCLES = 1;
// A command that only allocates never reaches the array rank: its response is
// registered off the C+3 allocate and the producer re-presents at C+4, so the
// client face retires one such command every five cycles.
constexpr uint32_t L1_CLIENT_ALLOC_CADENCE_CYCLES = 5;
// A port-consuming command's outcome is registered off its grant (grant+1)
// and the producer re-presents the cycle after (grant+2): one command is in
// flight, and a bounce is still possible after the rank's load, so a second
// cannot be admitted behind it. The client face therefore recurs every
// GRANT_LATENCY + 2 = 6 cycles whatever the operation's N; the lane<->line
// port's own N-cycle regrant, tested at the successor's grant, is what bounds
// the cadence at max(6, N).
constexpr uint32_t L1_CLIENT_PORT_CADENCE_TRAIL_CYCLES = 2;
// Write-through record slots (§5.3.2's RTL note). A record occupies a slot
// from its scatter's grant to the cycle the transport accepts it — N+5 cycles,
// longer than the client face's own acceptance cadence, so a single slot would
// make that span the store's period. Two slots sustain one record per
// ceil((N+5)/2) cycles, under the face's own rate at every N, so a store paces
// at exactly the same N+2 as any other port-consuming command. The one place
// the record path binds is a chain of STORE secondaries, which is drain-paced:
// at the beat floor those drain one member per 5 cycles against the port's 4.
// At two occupied slots a scatter is not granted and the cache reports
// WRITE_BUFFER_FULL.
constexpr uint32_t L1_WRITE_RECORD_SLOTS = 2;

// A lane<->line operation that has been granted and is waiting out the data
// array's pipeline before its architectural effect lands. `delay` counts the
// cycles still owed; the effect is applied on the cycle it reaches zero, and
// the slots it populates become visible atomically there (§5.2.1).
struct LinePortApply {
    uint32_t delay = 0;
    LinePortDirection direction = LinePortDirection::GATHER;
    // GATHER payload: the target gather buffer — the (warp, entry) pair the
    // request's tag carried (§5.2.1) — and the lane values.
    uint32_t warp_id = 0;
    uint32_t gather_entry = 0;
    uint32_t lane_mask = 0;
    std::array<uint32_t, WARP_SIZE> values{};
    LoadGatherBufferFile::GatherWriteSource source =
        LoadGatherBufferFile::GatherWriteSource::HIT;
    // SCATTER payload: the composed line staged into the write buffer. A fill
    // install and a write-around store both suppress this (an install writes
    // memory's own data back nowhere; a written-around store's tap IS its
    // whole effect, so it does push).
    bool push_write_through = false;
    uint32_t line_addr = 0;
    // A fill install carries no lane data: on completion it installs the tag
    // and makes its primary drain-eligible.
    bool tag_install = false;
    uint32_t set = 0;
    uint32_t tag = 0;
    uint32_t primary_index = 0;
};

// A client command between its registered disposition and its grant. Exactly
// one is ever in flight: the rank's load reads the producer's slot and a
// bounce is still possible after it, so no second command is admitted behind.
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

// An MSHR release presented one cycle after its drain's grant, carrying the
// chain pin's clear when the drain retired the chain's last member.
struct PendingMSHRRelease {
    bool valid = false;
    uint32_t index = 0;
    bool clear_pin = false;
    uint32_t set = 0;
    uint32_t line_addr = 0;
};

// A miss disposition between its registered verdict and the cycle the MSHR
// file acts on it. The verdict at C decides the outcome class -- primary,
// secondary, or written around -- and the file allocates at C+3, on the same
// rank a hit's act rides, publishing the entry's read one cycle later.
struct PendingMissAlloc {
    bool valid = false;
    uint32_t delay = 0;
    MSHREntry entry{};
    // The fork the verdict took. The chain TAIL is not latched with it: a
    // resident chaining access has no install ahead of it, so its chain can
    // drain between the verdict and the allocate, and the link target is
    // re-read from the live file there (see commit_miss_alloc).
    bool merged_secondary = false;
};

// What the cache did with an accepted attempt. Published on the RTL-true
// outcome cycle so a producer can retire the attempt then rather than on a
// uniform conservative constant: an allocate-only outcome lands one cycle
// before a granted one, because a grant's response is registered off the
// grant while an allocate's is registered off the allocate.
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
    // The command's own issue cycle, carried through untouched so a consumer
    // can match the outcome to the attempt it presented.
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
    // True when grant_fill_install deferred because the target set was pinned
    // by a different line. The fill stays in pending_fill_ and is retried next
    // cycle.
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
    // The gather-buffer entry the coalescing unit claimed for this load. It
    // rides every one of the entry's line requests as the low half of §5.2's
    // opaque tag; the cache never interprets it and echoes it on the gather
    // writeback (§5.2.1).
    uint32_t gather_entry = 0;
    uint32_t lane_mask = 0;
    std::array<uint32_t, WARP_SIZE> results{};
    uint64_t issue_cycle = 0;
    uint32_t pc = 0;
    uint32_t raw_instruction = 0;
    // Quarter-bank packing of this request on the banked lane<->line
    // datapath, computed by the coalescer at staging (the per-lane addresses
    // live only there). 0 means "unbanked" (SimConfig::l1_banked_line_port
    // off); nonzero is the raw packing — in [4, 16] under the architectural
    // phased walk, [1, 7] under the dynamic scheme. The CHARGE is
    // resolve_port_beats(): max(WARP_SIZE / line_port_beat_lanes, cost) —
    // the whole-warp crossing is the floor in every mode, so quarter
    // spreading only ever adds beats.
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
    // The trailing `port_beat_cost` on both is the request's packing
    // carried from the coalescer — see LoadCommand::port_beat_cost for the
    // range and charge rule.
    bool process_load(uint32_t addr, uint32_t warp_id, uint32_t lane_mask,
                      const std::array<uint32_t, WARP_SIZE>& results,
                      uint64_t issue_cycle, uint32_t pc, uint32_t raw_instruction,
                      uint8_t port_beat_cost = 0, uint32_t gather_entry = 0);
    bool process_store(uint32_t line_addr, uint32_t warp_id, uint64_t issue_cycle,
                       uint32_t pc, uint32_t raw_instruction,
                       uint8_t port_beat_cost = 0);

    // REGISTERED command setters. Coalescing writes the staged slot;
    // commit() flips it into the committed slot; evaluate() processes the
    // cmd this cycle and unconditionally clears it (cache is memoryless —
    // no retry state). Whether processing succeeded is exposed via
    // next_cmd_ready(); on failure (port lost to FILL/secondary, MSHR
    // full, pin/wb conflict) the cmd is dropped and coalescing must
    // re-stage from its own retry state (the senior CoalSlot named by
    // slots_/senior_sel_).
    void set_next_load_cmd(uint32_t addr, uint32_t warp_id, uint32_t lane_mask,
                           const std::array<uint32_t, WARP_SIZE>& results,
                           uint64_t issue_cycle, uint32_t pc, uint32_t raw_instruction,
                           uint8_t port_beat_cost = 0, uint32_t gather_entry = 0);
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

    // REGISTERED forward publication of what the cache did with an accepted
    // attempt, on the cycle its outcome retires (spec §5.3, the controller's
    // registered response channel). A producer that holds a command for the
    // length of its attempt reads this to retire it: an ALLOCATED outcome
    // lands one cycle before a GRANTED one, because a grant's response is
    // registered off the array grant while an allocate's is registered off
    // the allocate. Valid for exactly one cycle per accepted attempt.
    const CacheAttemptOutcome& current_attempt_outcome() const {
        return attempt_outcome_.current();
    }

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
    // Bid the deferred fill for the network. On failure to install this
    // cycle, the fill stays in `pending_fill_` and retries next cycle.
    void grant_fill_install();
    void drain_chain_head();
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
    // Records reserved but not yet accepted by the transport: the compose taps
    // still walking, plus one for a record staged into the write buffer THIS
    // cycle (the slot is held through the cycle the transport takes it). This
    // is §5.3.2's record ledger, and it is what a scatter's grant is admitted
    // against.
    uint32_t records_in_flight() const;
    // The admission gate a SCATTER's grant is tested against: a free record
    // slot (L1_WRITE_RECORD_SLOTS), and room in the transport's write queue
    // for the record when it arrives. The second term is how transport
    // backpressure reaches the store: a full queue keeps records in their
    // slots, both slots fill, and the next scatter waits.
    bool write_record_admits() const;
    // Latch an accepted command's disposition into the one act slot.
    void accept_client_act(const ClientAct& act);
    // Cycles the client face stays busy after this command's grant, from its
    // accept-to-accept cadence.
    uint32_t client_post_grant_hold() const;
    // Bid the in-flight act for the network; it re-bids every cycle until its
    // resource is won.
    void grant_client_act();
    // Act on the registered miss disposition: allocate the entry, link it onto
    // its chain, and publish a primary's external read.
    void commit_miss_alloc();
    // True while a miss disposition naming `line_addr` has not yet allocated.
    // The chain pin's clear is suppressed inside that shadow: the entry about
    // to join the chain would otherwise be orphaned behind the release of the
    // member that closes it.
    bool miss_alloc_shadows_line(uint32_t line_addr) const;
    // True when anything still holds `line_addr`'s chain open at the cycle a
    // release would clear its pin — another valid entry, or a registered miss
    // disposition that has not allocated yet.
    bool chain_survives_release(uint32_t line_addr, uint32_t released) const;
    // §5.4's read hold. True while a write-through record for `line_addr` is
    // still INSIDE the cache — reserved, composing, or held in a record slot —
    // and therefore invisible to §5.3.2's read-ordering screen, which scans
    // the write buffer. An allocate (and with it the external read it issues)
    // waits while this stands.
    bool record_blinds_read(uint32_t line_addr) const;
    // Publish an accepted attempt's outcome on its own RTL-true cycle.
    void publish_outcome(CacheAttemptDisposition disposition, uint32_t warp_id,
                         bool is_store, uint64_t issue_cycle);

    // ── Shared lane<->line network (spec §5.3.1 *Port model*) ──────────────
    // One beat-serialized resource shared by both directions. An operation
    // holds it for its granted beat count — `line_port_beats_per_op_`
    // consecutive cycles under the unconditional charge, or the same count
    // floored plus the request's bank-packing excess under the banked charge —
    // and the array answers it `L1_ARRAY_RESULT_TRAIL_CYCLES` past its last
    // beat. The architectural application — the gather-buffer write for a
    // GATHER, the write-buffer enqueue for a SCATTER — lands there, still
    // atomically, keeping §5.2.1's atomic-at-extraction-completion contract.
    //
    // True when the network can accept a new operation: it owes no beats
    // from an earlier grant (committed countdown) and no operation has
    // already been granted this cycle (staged countdown).
    bool line_port_free() const;
    // The data array's row-qualified store turnaround (§5.3.1 *Port model*):
    // a reader of the row a writer is still composing into is refused until
    // that writer's last array write has been accepted. Writer -> writer and
    // writer -> different-row reader pay nothing.
    bool reader_blocked_by_writer(uint32_t set) const;
    // True while the controller's single command slot is occupied — the act of
    // an accepted command has not been granted yet, or its cadence hold has
    // not expired. A command presented against a busy face is refused and
    // re-presented by the coalescer.
    bool client_face_busy() const;
    // Enqueue a granted operation's deferred effect. `beats` is the grant's own
    // charge; the trail is the array's for a GATHER and the compose tap's for a
    // SCATTER.
    void schedule_apply(LinePortApply apply, uint32_t beats);
    // Land every deferred effect whose delay has expired. Runs ahead of every
    // grant site and ahead of this cycle's command processing, so a command
    // racing a tag install sees it.
    void apply_line_port_results();
    // Present the release a drain staged one cycle ago: free the entry and,
    // when it retired the chain's last member, clear the set's chain pin.
    void retire_pending_release();
    // Step the transport's read-ordering screen: one warm-up cycle per read
    // head, then submit if the registered any-match verdict is clear.
    void step_external_reads();
    // Resolve a command-carried beat cost to the count a grant charges:
    // max(`line_port_beats_per_op_`, cost). A cost of 0 (the unbanked
    // staging value) charges the unconditional default, and a banked cost
    // charges the same default as a FLOOR — the whole-warp crossing is never
    // cheaper than its unconditional beats (the sequencer has no
    // population-dependent early exit in either mode); bad bank packing only
    // ever ADDS beats (cost > beats_per_op, up to 7).
    uint32_t resolve_port_beats(uint8_t port_beat_cost) const {
        return std::max(line_port_beats_per_op_,
                        static_cast<uint32_t>(port_beat_cost));
    }
    // Claim the network for `beats` cycles on behalf of an operation crossing
    // in `direction` into cache set `set`. Callers must have confirmed
    // line_port_free() (and, for a reader, reader_blocked_by_writer()).
    void claim_line_port(LinePortDirection direction, uint32_t set,
                         uint32_t beats);
    // Serve this cycle's beat of an in-flight operation and age the writer's
    // row-turnaround window. Runs ahead of every grant site.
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
    // by process_load / process_store / commit_miss_alloc,
    // observed mid-tick by CoalescingUnit::evaluate. No next/current pair —
    // coalescing reads this cycle's value to make a same-cycle bail
    // decision (single-cycle backpressure path; tags_/write_buffer_/
    // pending_fill_ all source from registered state). drive() asserts;
    // reset() de-asserts (default false / NONE). Not enrolled via
    // register_state (Wire is not a RegBase).
    Wire<bool> stalled_;
    Wire<CacheStallReason> stall_reason_;
    // COMBINATIONAL same-tick scratch: the set an install completed into this
    // cycle, or -1 if none. Produced by apply_line_port_results (the install's
    // tag write), consumed later in the same tick by process_load /
    // process_store to reject a command racing the install to the same set
    // (fill-conflict retry). Reset to -1 at the top of evaluate() and again
    // at commit(): its lifetime is exactly one tick, so it must not leak
    // past the tick boundary. The commit() reset is redundant in production
    // (evaluate()'s top-of-tick reset governs) but makes the field's
    // same-tick lifetime explicit for the direct-API test path.
    // Wire<int32_t> with a non-default value of -1 (reset() restores the
    // -1 default). Intra-class signal — no public accessor; readers
    // (process_load/process_store) read wire_.value() directly.
    Wire<int32_t> fill_installed_set_{-1};
    // COMBINATIONAL same-tick scratch: the line address of the write-through
    // record staged into the write buffer this cycle, or -1 if none. The
    // read-ordering screen's equality covers it as well as the committed
    // entries, because the enqueue and the entry's appearance in the buffer
    // are one event architecturally (§5.3.2's RTL note).
    Wire<int64_t> staged_write_line_{-1};
    // The line whose chain-closing pin clear is PRESENTED this cycle, or -1.
    // A command for that line is refused and re-presented: the tag array and
    // the MSHR file are both registered, so a verdict taken on this cycle
    // would read a tail that is already departing and a pin already committed
    // to drop, and would chain onto a chain that no longer exists. One cycle
    // later both answers are honest. This is the model's form of the RTL's
    // allocate hold over the same window (`rtl/core/lsu_l1.sv`, AN ALLOCATE IS
    // HELD FOR THE CYCLE A CHAIN-CLOSING PIN CLEAR IS PRESENTED).
    Wire<int64_t> pin_cleared_line_{-1};
    // COMBINATIONAL same-tick scratch: asserted by step_external_reads on a
    // cycle a read head owns the wrapper face — because it submitted, or
    // because its verdict has not been computed yet — and read the same tick
    // by drain_write_buffer, which runs later in the sweep (§5.6, *reads
    // strictly over writes*).
    Wire<bool> read_holds_port_;
    // COMBINATIONAL same-tick scratch: asserted on the cycle handle_responses
    // takes a fill off the response queue. That cycle IS B — the fill FSM's
    // descriptor read — so the arbitration countdown starts the cycle after.
    Wire<bool> fill_taken_;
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
    // return. The FILL > secondary drain > HIT priority is applied at the
    // array command rank's load and never re-decided: grant_fill_install()
    // bids first, drain_chain_head() second, and the client act last.

    // REGISTERED forward command slots. Coalescing writes the staged slot
    // via set_next_load_cmd / set_next_store_cmd; commit() flips next →
    // current; evaluate() consumes the committed slot after the fill and
    // drain bids have taken their turn at the rank.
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
    // REGISTERED deferred-effect queue: the operations the network has granted
    // whose results are still inside the data array's pipeline. Grants are at
    // least `line_port_beats_per_op_` cycles apart and the trail is fixed, so
    // the effects land in grant order and never on the same cycle.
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
    // REGISTERED miss disposition: the outcome the verdict registered, waiting
    // out the act latency before the MSHR file allocates for it. Exactly one is
    // ever in flight — the client face holds the next command until this one's
    // outcome retires — which is also what makes the free-slot answer the
    // verdict read still true at the allocate.
    Reg<PendingMissAlloc> miss_act_;
    // REGISTERED external-read queue and the transport's read-ordering screen
    // (§5.3.2, §5.6.1). A primary miss pushes its read here at the allocate;
    // the head spends one warm-up cycle while its any-match verdict against
    // the write buffer is computed, then submits if the verdict is clear.
    // `read_screen_valid_` clears on every pop, so a verdict is never applied
    // to a head it was not computed for.
    Reg<std::deque<PendingExternalRead>> read_queue_;
    Reg<bool> read_screen_valid_;
    Reg<bool> read_screen_match_;
    // REGISTERED forward publication of an accepted attempt's outcome, on the
    // cycle the RTL's response channel carries it: an allocate-only outcome at
    // the allocate + 1, a granted one at the grant + 1. Wrapped as a PulseReg
    // so it self-clears — the outcome is an event, not a level.
    PulseReg<CacheAttemptOutcome> attempt_outcome_;
    // Beats one lane<->line operation occupies the network under the
    // unconditional charge (and the cost a command-carried 0 resolves to):
    // WARP_SIZE / SimConfig::line_port_beat_lanes, asserted to divide
    // evenly. Also the fixed charge of every fill — a fill installs the
    // whole line, which the banked datapath streams at one bank-width group
    // per beat regardless of the primary's lane population.
    uint32_t line_port_beats_per_op_;  // config
};

} // namespace gpu_sim
