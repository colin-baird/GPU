#pragma once

#include "gpu_sim/types.h"
#include "gpu_sim/timing/execution_unit.h"
#include "gpu_sim/timing/reg.h"
#include "gpu_sim/stats.h"
#include <array>
#include <cstdint>
#include <vector>

namespace gpu_sim {

// ── Gather-file writeback pipeline depth (spec §5.2.1) ──────────────────────
// The values are block RAM and the round-robin selection is a pipeline stage,
// so a completed buffer's writeback request follows its completion by three
// cycles: the pick, the read issue from the registered winner, and the RAM's
// own output register. Writing T for the first cycle a buffer's completion is
// visible, the request stands at T+3 with its data face already stable. The
// x0 drop pays none of it — it reads the completion directly, touches no
// shared resource and traverses no selection.
constexpr uint32_t LSU_GATHER_WB_REQUEST_CYCLES = 3;

// Per-resident-warp load gather buffer. Holds the per-lane values for an
// in-flight load; the single writeback is emitted once all 32 slots are filled.
// See §5.2.1 of the architectural spec.
struct LoadGatherBuffer {
    bool busy = false;
    uint8_t dest_reg = 0;
    std::array<uint32_t, WARP_SIZE> values{};
    std::array<bool, WARP_SIZE> slot_valid{};
    uint32_t filled_count = 0;
    uint32_t pc = 0;
    uint64_t issue_cycle = 0;
    uint32_t raw_instruction = 0;
    // The load's active mask (§2.6), latched at claim time. Completion is
    // filled_count == popcount(expected_mask), not filled_count == WARP_SIZE
    // -- a divergent load's inactive lanes never receive a fill and must not
    // block retirement. Defaults to all-ones so a uniform load's completion
    // check reduces to filled_count == WARP_SIZE.
    uint32_t expected_mask = 0xFFFFFFFFu;
    // Registered completion. Set at the commit that latches the fill bringing
    // filled_count up to popcount(expected_mask), so it is first readable the
    // cycle AFTER that fill lands, and cleared by the release or the x0 drop.
    // The pick and the drop both read this level rather than re-deriving the
    // equality every cycle for every buffer.
    bool complete = false;
};

// The writeback request between the round-robin pick and the arbiter's accept.
// `cycles_left` counts the pick's own registered cycle plus the value RAM's
// two-cycle read; at zero the request stands with its data face stable. Only
// one is ever in flight — there is one RAM read port and one writeback face,
// so completions are serialized and no second read is issued until the present
// one is accepted.
struct GatherWritebackRequest {
    bool valid = false;
    uint32_t warp_id = 0;
    uint32_t cycles_left = 0;
};

// REGISTERED claim-request slot. Coalescing's claim() writes the staged
// claim_request_; gather_file_.evaluate() consumes the committed
// claim_request_ at the top of the next tick and applies the metadata + busy
// mutation.
struct GatherClaimRequest {
    bool valid = false;
    uint32_t warp_id = 0;
    uint8_t dest_reg = 0;
    uint32_t pc = 0;
    uint64_t issue_cycle = 0;
    uint32_t raw_instruction = 0;
    // The load's active mask (§2.6), forwarded to LoadGatherBuffer::expected_mask
    // when the deferred claim is applied.
    uint32_t active_mask = 0xFFFFFFFFu;
};

// REGISTERED buffer-release slot. consume_result() is a pure read of
// committed buffer state; instead of mutating the consumed buffer in place
// it stages the release here. commit() applies the release (busy=false,
// slot_valid cleared, filled_count=0) and advances the round-robin pointer.
// Cost: a gather result re-claim by the same warp is visible one cycle later
// (the release lands at commit, not mid-evaluate).
//
// Backed by Wire<GatherReleaseRequest> — see next_release_ in
// LoadGatherBufferFile. The wire is driven inside consume_result() (a
// same-cycle backward-going staging signal) and consumed + reset inside
// commit() at the cycle boundary — an intra-class signal whose role spans one
// tick.
struct GatherReleaseRequest {
    bool valid = false;
    uint32_t warp_id = 0;
};

// One gather buffer per resident warp, registered with the writeback arbiter
// as an ExecutionUnit source so its full-32-lane writebacks arbitrate alongside
// ALU/MUL/DIV/TLOOKUP results.
//
// The fill presentation is genuinely double-buffered. The cache's
// FILL/secondary/HIT writes land in the staged buffers; commit() flips
// staged -> committed; consume_result() reads committed buffers and is a
// pure read of committed state. This makes the cache -> gather -> wb_arbiter
// forward edge a REGISTERED edge whose result is independent of where
// wb_arbiter sits in the evaluate sweep relative to the cache. The claim's
// busy/metadata mutation (evaluate()) lands in the staged copy alone, so the
// busy level a claim raises is visible to the coalescing unit only on the
// following cycle — the registered publication §5.2.1 states.
//
// buffers_, claim_request_, has_result_, rr_pointer_ and wb_request_ are all
// Reg<T>. next_release_ is a Wire<GatherReleaseRequest> — the intra-class
// staging slot consume_result() drives and commit() consumes + resets at the
// cycle boundary. next_port_claimed_ is also a Wire<bool> — intra-class port
// arbitration written and read inside the class via try_write()/commit();
// reset point is the OWNER'S commit() rather than the top of evaluate because
// the claim must persist across the whole tick.
class LoadGatherBufferFile : public ExecutionUnit, public RegisteredStage {
public:
    enum class GatherWriteSource : uint8_t { HIT, FILL };

    LoadGatherBufferFile(uint32_t num_warps, Stats& stats);

    bool current_busy(uint32_t warp_id) const;
    // True when this warp cannot claim a buffer for a load with destination
    // `dest_reg` — no free entry, or an entry with the same destination is
    // already outstanding (x0 included). With one entry per warp this reduces
    // to current_busy().
    bool current_claim_blocked(uint32_t warp_id, uint8_t dest_reg) const;
    uint32_t warp_of(uint32_t entry_index) const {  // timing-naming-allow: pure config-derived index geometry, reads no clocked state
        return entry_index / entries_per_warp_;
    }

    // Stages a REGISTERED claim into the staged claim_request_. The buffer's
    // busy flag and metadata are applied at the next tick by evaluate()
    // reading the committed claim_request_. Coalescing's per-warp claim/use
    // protocol guarantees at most one claim per cycle (it processes one FIFO
    // entry at a time), so a single-slot request is sufficient. `active_mask`
    // (§2.6) is latched into the claimed buffer's expected_mask, defining
    // completion as filled_count == popcount(active_mask); defaults to
    // all-ones for uniform (non-divergent) callers.
    void claim(uint32_t warp_id, uint8_t dest_reg, uint32_t pc,
               uint64_t issue_cycle, uint32_t raw_instruction,
               uint32_t active_mask = 0xFFFFFFFFu);

    // Attempts to write `values` for the lanes selected by `lane_mask` into the
    // gather buffer for `warp_id`. Returns false iff another source already
    // used this buffer's port this cycle (HIT path can collide with FILL).
    // The write lands in the staged buffers; it becomes visible via
    // buffer() / current_has_result() after the next commit().
    bool try_write(uint32_t warp_id, uint8_t dest_reg, uint32_t lane_mask,
                   const std::array<uint32_t, WARP_SIZE>& values,
                   GatherWriteSource source);
    // Warp-keyed form: routes to the warp's single outstanding entry. Legal
    // only while the warp has exactly one entry busy — always true at one
    // entry per warp — and asserted otherwise.
    bool try_write(uint32_t warp_id, uint32_t lane_mask,
                   const std::array<uint32_t, WARP_SIZE>& values,
                   GatherWriteSource source);

    // ExecutionUnit interface
    // seed_next() seeds staged buffers from committed buffers so the
    // per-cycle accumulating try_write() calls extend committed state and
    // any buffer not written this cycle carries forward. TimingModel::tick()
    // calls this every cycle (the gather buffer is NOT frozen by the
    // writeback stall). evaluate() applies a deferred claim from the
    // committed claim_request_; the tick sweep places this evaluate before
    // cache.evaluate() so any same-cycle FILL/HIT write observes the
    // freshly-applied claim metadata.
    void seed_next() override;
    void evaluate() override;
    void commit() override;
    void reset() override;

    // Panic flush hook. Called at the commit-phase boundary when the panic
    // signal becomes active. Delegates to reset().
    void flush();
    // REGISTERED has-result. Returns the committed has_result_ flag (latched
    // at commit when filled_count reaches popcount(expected_mask) for any
    // buffer, §2.6); the writeback arbiter and timing-model drain checks see
    // committed state for this source.
    bool current_has_result() const override { return has_result_.current(); }
    // Pure read of committed buffers_; stages a release into next_release_
    // which commit() applies.
    WritebackEntry consume_result() override;
    ExecUnit get_type() const override { return ExecUnit::LDST; }
    // LoadGatherBufferFile is a writeback source (consumed by the writeback
    // arbiter), never a scheduler dispatch target. The scheduler routes
    // LDST instructions to LdStUnit, so current_busy() is a constant false
    // that the scheduler never queries.
    bool current_busy() const override { return false; }

    // True while any buffer is claimed or a writeback request is in flight.
    // The pipeline-drain check needs it because the request trails a
    // completion by LSU_GATHER_WB_REQUEST_CYCLES, a window in which the cache
    // and the coalescing unit can both already read idle.
    bool current_file_busy() const;

    uint32_t num_buffers() const { return num_warps_ * entries_per_warp_; }
    // Returns the committed buffer state. A try_write() this cycle is
    // visible only after the next commit().
    const LoadGatherBuffer& buffer(uint32_t warp_id) const {
        return buffers_.current()[warp_id];
    }

private:
    // Shared indexed writer behind both try_write forms: the port-claim
    // check, the lane fill, and the port-claim drive.
    bool write_at(uint32_t entry_index, uint32_t lane_mask,
                  const std::array<uint32_t, WARP_SIZE>& values,
                  GatherWriteSource source);
    // Fallback target for a lookup matching no entry: the warp's base entry
    // at one entry per warp; throws (NDEBUG-proof) at more than one, where
    // the target would be ambiguous.
    uint32_t base_entry_or_fatal(uint32_t warp_id, const char* context) const;

    uint32_t num_warps_;  // config
    // Entries per warp: 1 (RTL-true default), 4 under the experimental
    // GPU_SIM_COMBO=1 variant. Buffers are indexed warp * entries_per_warp_ +
    // e; the writeback request/release carry the flat entry index in their
    // warp_id field. Entry routing keys on (warp, dest_reg), unique because
    // the scoreboard's WAW gate forbids a second in-flight write to one rd.
    uint32_t entries_per_warp_ = 1;  // config
    Stats& stats_;        // config (back-pointer)
    // Double-buffered fill presentation. buffers_.current() is the committed
    // state read by consume_result() / buffer() / current_busy();
    // buffers_.next_mut() accumulates this cycle's try_write() fills and
    // the staged claim/release. commit_all() flips next -> current.
    Reg<std::vector<LoadGatherBuffer>> buffers_;
    // Round-robin scan pointer over completed buffers. commit() advances it
    // (writes next_mut()) when a release is applied; commit_all() flips.
    // Auto-seed (next_=current_) at the top of each tick is identical to
    // "value just carries forward" semantics.
    Reg<uint32_t> rr_pointer_;
    // Single-port invariant guard for the cache's line-to-gather-buffer
    // extraction port (§5.3 Port model: FILL > secondary > HIT). A fill
    // install carries no lane data and never calls try_write(); the single
    // caller today is the cache's deferred-apply pass
    // (L1Cache::apply_line_port_results), which grants at most one apply per
    // cycle, so try_write() reading next_port_claimed_.value() true would mean
    // two applies landed on the port in one cycle — an invariant violation,
    // not a live arbitration outcome. commit() resets the wire at end-of-cycle
    // so the next tick starts unclaimed. Intra-class signal — not cross-stage,
    // so no public next_*() accessor; readers (try_write) read wire_.value()
    // directly. Reset point is the OWNER'S commit() (not the top of evaluate
    // as the cross-stage Wire pattern dictates) because the claim must persist
    // across the whole tick, only clearing at the cycle boundary.
    Wire<bool> next_port_claimed_;

    // PulseReg<GatherClaimRequest>. claim() writes claim_request_.next_mut();
    // commit() flips next -> current; evaluate() consumes the committed
    // slot at the top of the next tick. seed_next() defaults next_ to T{}
    // each tick via PulseReg::seed(), so a cycle on which coalescing does
    // not claim latches the slot to invalid at commit — the
    // memoryless-consumer contract encoded in the type.
    PulseReg<GatherClaimRequest> claim_request_;

    // REGISTERED buffer-release slot. consume_result() reads the committed
    // buffer (a pure read) and drives the wire here; commit() reads it and
    // applies the release (busy=false, slot_valid cleared, filled_count=0,
    // rr_pointer_ advanced). At most one buffer retires per cycle (single
    // writeback arbiter port), so a single-slot signal is sufficient.
    //
    // Wire<GatherReleaseRequest>. An intra-class signal whose producer
    // (consume_result()) and consumer (commit()) both run within one tick.
    // consume_result() drives the wire; commit() reads .value(), applies the
    // release, then reset()s the wire at the cycle boundary — matching the
    // convention of next_port_claimed_ (reset point is the OWNER'S commit()). Not a Reg because it has no committed twin: consume_result()
    // and commit() both run inside the same tick, so the wire only needs to
    // live for the span of one evaluate-commit pair. Not enrolled via
    // register_state() (Wire is not a RegBase).
    Wire<GatherReleaseRequest> next_release_;

    // REGISTERED has-result flag. commit() stages it true exactly when the
    // in-flight request's countdown has reached zero, then commit_all()
    // flips. The writeback arbiter reads it via current_has_result() ->
    // has_result_.current().
    Reg<bool> has_result_;

    // The in-flight writeback request. evaluate() picks a winner into it
    // round-robin from rr_pointer_ over the buffers whose registered
    // completion is set and whose destination is not x0; commit() walks the
    // countdown and clears the slot when the arbiter accepts.
    Reg<GatherWritebackRequest> wb_request_;
};

} // namespace gpu_sim
