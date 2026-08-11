#pragma once

#include "gpu_sim/timing/execution_unit.h"
#include "gpu_sim/timing/operand_collector.h"
#include "gpu_sim/timing/reg.h"
#include "gpu_sim/stats.h"
#include <deque>
#include <optional>

namespace gpu_sim {

class WritebackArbiter;

// ── Address-generation pipeline depths (spec §5.1) ──────────────────────────
// The AGU is a two-rank select→add beat walk: a lane slice is selected into the
// operand rank on one cycle and meets the adder bank on the next, so the walk's
// last select is followed by a drain cycle in which the add rank finishes
// alone. Writing A for the cycle an operation is accepted and BEATS for its
// beat count (`ceil(WARP_SIZE / num_ldst_units)`):
//
//   A .. A+BEATS-1   the beat selects, one lane slice per cycle
//   A+BEATS          the drain cycle
//   A+BEATS+1        the final beat record — and with it the entry's meta —
//                    reaches the decoupling FIFO
//
// The unit is therefore occupied for BEATS+1 cycles and accepts its next
// operation on the very cycle the previous entry's meta is pushed; the FIFO's
// occupancy accounting runs from an entry's first beat push, which is what
// keeps the admission gate exact across that overlap.
constexpr uint32_t LSU_AGEN_DRAIN_CYCLES = 1;
// The meta record reaches the FIFO one cycle after the unit frees: the last
// beat's sum is registered on the edge that ends the drain cycle.
constexpr uint32_t LSU_AGEN_META_PUSH_LAG_CYCLES = 1;

struct AddrGenFIFOEntry {
    bool valid = false;
    uint32_t warp_id = 0;
    uint8_t dest_reg = 0;
    bool is_load = false;
    bool is_store = false;
    TraceEvent trace;  // Contains addresses, store data, etc.
    uint64_t issue_cycle = 0;
};

class LdStUnit : public ExecutionUnit, public RegisteredStage {
public:
    // shared_fifo_depth defaults to fifo_depth so existing unit-test
    // constructions (LdStUnit{units, depth, stats}) keep working without
    // explicitly passing a shared-FIFO depth they do not exercise.
    LdStUnit(uint32_t num_ldst_units, uint32_t fifo_depth,
             uint32_t shared_fifo_depth, Stats& stats);
    LdStUnit(uint32_t num_ldst_units, uint32_t fifo_depth, Stats& stats)
        : LdStUnit(num_ldst_units, fifo_depth, fifo_depth, stats) {}

    bool current_busy() const override { return busy_.current(); }
    // LdSt is a full seed_next participant. Address generation is multi-cycle
    // — while an addr-gen op is in flight evaluate() consumes
    // busy_/walk_left_/pending_entry_/push_slot_ from the prior cycle — so
    // these are genuine carry-forward. seed_all() re-establishes them at tick top.
    // The addr-gen FIFO itself lives on TimingModel (a cross-stage RegFifo
    // peer of LdStUnit / CoalescingUnit) and is committed in TimingModel's
    // dedicated ungated cross-stage FIFO commit pass, so it is not part of
    // this stage's RegisteredStage list.
    void seed_next() override { seed_all(); }
    void evaluate() override;
    void commit() override;
    void reset() override;
    bool current_has_result() const override;
    WritebackEntry consume_result() override;
    ExecUnit get_type() const override { return ExecUnit::LDST; }

    void accept(const DispatchInput& input, uint64_t cycle);

    // Nullptr-tolerant back-pointers for unit tests.
    void set_operand_collector(class OperandCollector* opcoll) {
        opcoll_ = opcoll;
    }
    void set_writeback_arbiter(class WritebackArbiter* arbiter) {
        wb_arbiter_ = arbiter;
    }
    void set_sim_cycle(const uint64_t* cycle) { sim_cycle_ = cycle; }
    // Cross-stage addr-gen FIFO back-pointer. The FIFO is declared as a
    // direct member of TimingModel (a peer of this stage and the consumer
    // CoalescingUnit, not a member of either); TimingModel hands a
    // back-pointer to both stages at construction. Committed in
    // TimingModel's dedicated ungated cross-stage FIFO commit pass — NEVER
    // enrolled in this stage's gated commit_all(). nullptr-tolerant for
    // unit tests that exercise the stage in isolation (those tests use the
    // unit-test-only addr_gen_fifo_test_only_ storage path below).
    void set_addr_gen_fifo(RegFifo<AddrGenFIFOEntry>* fifo) {
        addr_gen_fifo_ = fifo;
    }
    // Cross-stage shared-memory FIFO back-pointer. The SECOND decoupling FIFO,
    // peer of LdStUnit (producer) and SharedMemoryUnit (consumer), declared on
    // TimingModel. Same ownership/commit convention as addr_gen_fifo_:
    // committed in commit_cross_stage_fifos() (ungated), NEVER in this stage's
    // gated commit_all(). The AGU selects the push target FIFO by trace flag:
    // is_shared_load / is_shared_store -> shared_mem_fifo_, otherwise (is_load
    // / is_store) -> addr_gen_fifo_. nullptr-tolerant for unit tests.
    void set_shared_mem_fifo(RegFifo<AddrGenFIFOEntry>* fifo) {
        shared_mem_fifo_ = fifo;
    }

    // Cross-stage addr-gen FIFO accessors. The FIFO lives on TimingModel
    // and is committed in its dedicated ungated cross-stage commit pass.
    // LdStUnit::evaluate() stages the push gated on
    // !wb_arbiter_->next_writeback_stall() (the literal simulator
    // translation of the RTL wr_en && !stall AND-gate);
    // CoalescingUnit::evaluate() stages the pop unconditionally on its pop
    // decision. Both intents apply atomically pop-then-push at the
    // cross-stage commit pass. On a stalled cycle: producer's pipeline
    // registers freeze (LdStUnit's own commit_all() is gated and early-
    // returns), so its push is naturally re-staged on the resumed cycle;
    // the consumer's pop still applies, draining the FIFO normally.
    //
    // The accessors below are kept as delegating reads of the back-pointed
    // FIFO for compatibility with the many external callers (scheduler,
    // snapshot builder, drained queries, unit tests).
    bool current_fifo_empty() const {
        return addr_gen_fifo_ ? addr_gen_fifo_->current_empty() : true;
    }
    const AddrGenFIFOEntry& current_fifo_front() const {
        return addr_gen_fifo_->current_front();
    }
    bool busy() const { return busy_.current(); }
    // Cycles of walk (plus its drain) still owed by the in-flight operation.
    // Zero while an accepted operation is held at the admission gate with its
    // walk not yet started, and zero again once the walk has handed its entry
    // to the push slot.
    uint32_t current_cycles_remaining() const { return walk_left_.current(); }
    // True while an accepted operation is waiting for a free FIFO entry with
    // its walk not yet started. The gate is checked once, before the walk,
    // which is what makes the walk itself unstallable.
    bool current_gate_held() const {
        return busy_.current() && walk_left_.current() == 0;
    }
    // True while a finished entry stands on the push face waiting for its push
    // cycle. The unit is already free by then and the FIFO does not hold the
    // entry yet, so the drain checks have to ask for this separately or an
    // operation would count as retired one cycle before it exists anywhere.
    bool current_push_pending() const { return push_slot_.current().valid; }
    // True when any GLOBAL-memory op of this warp sits in the AGU walk, the
    // push slot, or the global addr FIFO. Read by the scheduler's experimental
    // per-warp memory issue gate (GPU_SIM_ISSUE_BLOCK / GPU_SIM_COMBO).
    bool current_holds_global_warp(uint32_t w) const {
        auto is_global = [](const AddrGenFIFOEntry& e) {
            return e.valid && !e.trace.is_shared_load && !e.trace.is_shared_store;
        };
        const AddrGenFIFOEntry& pend = pending_entry_.current();
        if (busy_.current() && is_global(pend) && pend.warp_id == w) return true;
        const AddrGenFIFOEntry& ps = push_slot_.current();
        if (is_global(ps) && ps.warp_id == w) return true;
        for (const auto& e : current_fifo_entries()) {
            if (e.warp_id == w) return true;
        }
        return false;
    }
    std::optional<uint32_t> active_warp() const {
        if (!busy_.current()) return std::nullopt;
        return pending_entry_.current().warp_id;
    }
    const AddrGenFIFOEntry* pending_entry() const {
        return pending_entry_.current().valid ? &pending_entry_.current() : nullptr;
    }
    // FIFO view for trace dumps. Reads the stable committed deque (same state
    // observed by coalescing during evaluate this cycle).
    const std::deque<AddrGenFIFOEntry>& current_fifo_entries() const {
        return addr_gen_fifo_ ? addr_gen_fifo_->current() : empty_fifo_view_;
    }
    // Size accessor for upstream issue-gate bookkeeping (LDST FIFO
    // accounting). REGISTERED: reads the committed addr-gen FIFO.
    uint32_t current_fifo_size() const {
        return addr_gen_fifo_
            ? static_cast<uint32_t>(addr_gen_fifo_->current_size())
            : 0u;
    }

    // The addr-gen FIFO's configured depth (SimConfig addr_gen_fifo_depth).
    // Static after construction; the scheduler's LDST FIFO-occupancy gate
    // uses it as the issue ceiling.
    uint32_t current_fifo_capacity() const { return fifo_depth_; }

    // REGISTERED size/capacity accessors for the SECOND (shared-memory) FIFO.
    // Same shape as current_fifo_size() / current_fifo_capacity() for the
    // global path. Consumed by WarpScheduler::evaluate()'s LDST-issue gate to
    // refuse a SHARED-typed issue when the shared FIFO would overflow.
    uint32_t current_shared_fifo_size() const {
        return shared_mem_fifo_
            ? static_cast<uint32_t>(shared_mem_fifo_->current_size())
            : 0u;
    }
    uint32_t current_shared_fifo_capacity() const { return shared_fifo_depth_; }

    // REGISTERED accessors over the SECOND (shared-memory) cross-stage FIFO.
    // Same shape as current_fifo_empty() / current_fifo_front() for the
    // global path. Consumed by SharedMemoryUnit::evaluate() as the cross-stage
    // FIFO read of last cycle's committed front (the producer-consumer
    // forward REGISTERED edge LdStUnit -> SharedMemoryUnit).
    bool current_shared_fifo_empty() const {
        return shared_mem_fifo_ ? shared_mem_fifo_->current_empty() : true;
    }
    const AddrGenFIFOEntry& current_shared_fifo_front() const {
        return shared_mem_fifo_->current_front();
    }

    // Beats in one operation's walk: the lane slices the adder bank is wide
    // enough to serve per cycle. The decoupling FIFO is beat-shaped to match,
    // so this is also the number of beats the coalescing unit unloads per
    // entry. Static after construction.
    uint32_t current_addr_gen_beats() const {
        return (WARP_SIZE + num_ldst_units_ - 1) / num_ldst_units_;
    }

    // Address-generation occupancy, BEATS + LSU_AGEN_DRAIN_CYCLES cycles.
    // The addr-gen stage holds exactly one op at a time (a single busy_ flag
    // — accept() unconditionally overwrites it), so it is an iterative
    // structural hazard distinct from the addr-gen FIFO. The scheduler arms
    // its unit_busy_[LDST] countdown with this value so two LDST ops are
    // never issued closely enough for the second to clobber the first
    // mid-address-generation. Static after construction.
    uint32_t current_addr_gen_latency() const {
        return current_addr_gen_beats() + LSU_AGEN_DRAIN_CYCLES;
    }

    // REGISTERED monotonic count of ops ever pushed into the addr-gen FIFO,
    // incremented at the commit-phase push (the same event
    // current_fifo_size() reflects). The scheduler's LDST FIFO-occupancy
    // gate computes the in-transit population as
    // (ldst_issued_total_ - current_fifo_total_pushes()); see warp_scheduler.
    // This accessor returns the committed slot for the scheduler's
    // cross-stage REGISTERED read.
    uint32_t current_fifo_total_pushes() const { return fifo_total_pushes_.current(); }

private:
    uint32_t num_ldst_units_;     // config
    uint32_t fifo_depth_;         // config (global-memory addr-gen FIFO)
    uint32_t shared_fifo_depth_;  // config (shared-memory FIFO)
    Stats& stats_;                // back-pointer

    // Per-cycle iterative state. The addr-gen FIFO itself is a RegFifo
    // declared on TimingModel and reached via the addr_gen_fifo_
    // back-pointer below (cross-stage ownership pattern — see public-section
    // comment above).
    Reg<bool> busy_;
    // Cycles of walk + drain still owed. Armed only once the admission gate
    // passes, so a zero value under busy_ means "held at the gate".
    Reg<uint32_t> walk_left_;
    Reg<AddrGenFIFOEntry> pending_entry_;
    // The finished entry between the drain cycle and its push. It holds the
    // final beat record, so it already occupies a FIFO entry as far as the
    // admission gate is concerned — the accounting the RTL FIFO runs from an
    // entry's first beat push.
    Reg<AddrGenFIFOEntry> push_slot_;
    // Back-pointer to the cross-stage addr-gen FIFO. The actual RegFifo
    // lives on TimingModel as a peer of LdStUnit / CoalescingUnit and is
    // committed in TimingModel's dedicated ungated cross-stage FIFO commit
    // pass. Wired here via set_addr_gen_fifo() at construction.
    // nullptr-tolerant for unit tests that exercise this stage in isolation.
    RegFifo<AddrGenFIFOEntry>* addr_gen_fifo_ = nullptr;  // back-pointer: the FIFO itself is enrolled and committed at the TimingModel-owned cross-stage commit pass.
    // Cross-stage shared-memory FIFO back-pointer. Same ownership convention
    // as addr_gen_fifo_ above. Selected as the push target when
    // pending_entry_.trace.is_shared_load / is_shared_store is set.
    RegFifo<AddrGenFIFOEntry>* shared_mem_fifo_ = nullptr;  // back-pointer: cross-stage FIFO peer owned by TimingModel.
    // Empty fallback view returned by current_fifo_entries() when the back-
    // pointer is null (unit-test paths). const-after-construction sentinel —
    // not state, just a return-by-reference target for the nullptr branch.
    const std::deque<AddrGenFIFOEntry> empty_fifo_view_{};  // config
    // Monotonic push counter. Incremented in commit() on the cycle the
    // staged push lands in the cross-stage addr-gen FIFO — the same cycle
    // the op becomes visible to consumers via current_fifo_size(). The
    // gating is consistent: LdStUnit::evaluate() conditions stage_push on
    // !writeback_stall (the RTL wr_en mask), and LdStUnit::commit() is
    // itself gated on the same signal, so push_staged_this_cycle_ is
    // driven iff the FIFO will receive the push at the cross-stage commit
    // pass that runs after this stage's commit.
    //
    // The increment runs inside this stage's writeback-stall-gated commit
    // body (before commit_all() flips the other Regs), so the staged
    // increment lands atomically with the rest of this stage's commit. It
    // is then read cross-stage by WarpScheduler::evaluate() on the NEXT
    // tick via current_fifo_total_pushes() — a REGISTERED cross-stage read
    // (scheduler upstream of LDST, see warp_scheduler.h). The sole
    // same-evaluate self-read in commit() reads .next() (intra-stage
    // staged self-read; commit() is the sole producer).
    Reg<uint32_t> fifo_total_pushes_;

    // Per-cycle scratch flags for Stats relocation. evaluate() assigns
    // busy_this_cycle_ fresh; accept() sets accepted_this_cycle_. Both
    // consumed at commit() so a re-evaluated stalled cycle does not
    // double-count ldst_stats.
    Wire<bool> busy_this_cycle_;
    Wire<bool> accepted_this_cycle_;
    // Per-cycle Wire tracking whether evaluate() staged a push onto the
    // cross-stage addr-gen FIFO. Consumed at commit() to advance
    // fifo_total_pushes_ in lockstep with the push application (commit is
    // gated on the same writeback stall as the evaluate-time stage_push,
    // so the gating is automatic — if the stage's commit_all() doesn't run,
    // the Wire's de-assert is irrelevant because the counter increment is
    // skipped along with the commit).
    Wire<bool> push_staged_this_cycle_;

    // Nullptr-tolerant back-pointers for unit tests.
    OperandCollector* opcoll_ = nullptr;     // back-pointer
    WritebackArbiter* wb_arbiter_ = nullptr; // back-pointer
    const uint64_t* sim_cycle_ = nullptr;    // back-pointer
};

} // namespace gpu_sim
