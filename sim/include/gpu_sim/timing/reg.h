#pragma once

#include <cstddef>
#include <cstdint>
#include <deque>
#include <vector>

#if defined(GPU_SIM_REG_STATS) || defined(GPU_SIM_REG_VERIFY)
#include <cstring>
#include <type_traits>
#endif
#ifdef GPU_SIM_REG_STATS
#include "gpu_sim/timing/reg_stats.h"
#include <typeinfo>
#endif

namespace gpu_sim {

#if defined(GPU_SIM_REG_STATS) || defined(GPU_SIM_REG_VERIFY)
// Measurement / verification helpers. Compiled out entirely in a default
// build; shared by the census (GPU_SIM_REG_STATS) and the invariant checker
// (GPU_SIM_REG_VERIFY), either of which may be enabled without the other.
namespace reg_measure {

// Contiguous/sequence-container detection. `typename T::value_type` is not
// SFINAE-safe inside is_same_v for scalar T, so specialize instead.
template <typename T> struct is_seq_container : std::false_type {};
template <typename E, typename A> struct is_seq_container<std::vector<E, A>> : std::true_type {};
template <typename E, typename A> struct is_seq_container<std::deque<E, A>> : std::true_type {};
template <typename T> inline constexpr bool is_seq_container_v = is_seq_container<T>::value;

// Bytes one whole-value copy of `v` moves. Containers report their payload;
// everything else reports sizeof.
template <typename T>
inline std::size_t value_bytes(const T& v) {
    if constexpr (is_seq_container_v<T>) {
        return v.size() * sizeof(typename T::value_type);
    } else {
        (void)v;
        return sizeof(T);
    }
}

// True when the two values are byte-identical. Only defined for the shapes we
// can compare without an operator== on every payload struct; anything else
// reports "not equal", which under-reports spurious arms rather than
// over-reporting them.
template <typename T>
inline bool same_value(const T& a, const T& b) {
    if constexpr (std::is_trivially_copyable_v<T>) {
        return std::memcmp(&a, &b, sizeof(T)) == 0;
    } else if constexpr (is_seq_container_v<T>) {
        if constexpr (std::is_trivially_copyable_v<typename T::value_type>) {
            if (a.size() != b.size()) return false;
            for (std::size_t i = 0; i < a.size(); ++i) {
                if (std::memcmp(&a[i], &b[i], sizeof(typename T::value_type)) != 0) {
                    return false;
                }
            }
            return true;
        } else {
            return false;
        }
    } else {
        return false;
    }
}

// True when same_value() actually compares (rather than conservatively
// answering "different"). The verifier only asserts on these. Written as a
// partial specialization rather than a `||` over `typename T::value_type`:
// both operands of a variable-template `||` are instantiated, so the scalar
// case would hard-error on the missing member type.
template <typename T, bool = is_seq_container_v<T>>
struct comparable : std::bool_constant<std::is_trivially_copyable_v<T>> {};
template <typename T>
struct comparable<T, true>
    : std::bool_constant<std::is_trivially_copyable_v<typename T::value_type>> {};
template <typename T> inline constexpr bool is_comparable_v = comparable<T>::value;

} // namespace reg_measure
#endif

#ifdef GPU_SIM_REG_STATS
// `bytes_moved` counts what a copy-always Reg<T> WOULD move, so the census
// stays directly comparable across the dirty-flag change; `bytes_moved_armed`
// is what this build actually moves.
#define GPU_SIM_REG_COUNT_SEED()                                            \
    do {                                                                    \
        auto& s_ = stats();                                                 \
        const std::size_t b_ = reg_measure::value_bytes(current_);          \
        s_.seeds++;                                                         \
        s_.bytes_moved += b_;                                               \
        if (dirty_) { s_.seeds_armed++; s_.bytes_moved_armed += b_; }       \
    } while (0)
#define GPU_SIM_REG_COUNT_COMMIT()                                          \
    do {                                                                    \
        auto& s_ = stats();                                                 \
        const std::size_t b_ = reg_measure::value_bytes(next_);             \
        s_.commits++;                                                       \
        s_.bytes_moved += b_;                                               \
        if (dirty_) {                                                       \
            s_.commits_armed++;                                             \
            s_.bytes_moved_armed += b_;                                     \
            if (reg_measure::same_value(current_, next_)) {                 \
                s_.commits_armed_equal++;                                   \
            }                                                               \
        }                                                                   \
    } while (0)
#else
#define GPU_SIM_REG_COUNT_SEED() do { } while (0)
#define GPU_SIM_REG_COUNT_COMMIT() do { } while (0)
#endif

#ifdef GPU_SIM_REG_VERIFY
#include <cassert>
#include <type_traits>
// Paranoid mode: prove `!dirty_ ⇒ next_ == current_` on every clean seed and
// commit, for every type the comparison is meaningful on. Turning this on and
// running the full regression is what licenses the skip — it checks the
// invariant on every executed cycle rather than by inspection of the call
// sites. Costly (a full compare per clean call); measurement builds only.
#define GPU_SIM_REG_VERIFY_CLEAN()                                          \
    do {                                                                    \
        if constexpr (reg_measure::is_comparable_v<T>) {                    \
            if (!dirty_) {                                                  \
                assert(reg_measure::same_value(current_, next_) &&          \
                       "Reg<T> invariant violated: clean register whose "   \
                       "staged and committed values differ");               \
            }                                                               \
        }                                                                   \
    } while (0)
#else
#define GPU_SIM_REG_VERIFY_CLEAN() do { } while (0)
#endif

// ─── State primitives for the cycle-accurate timing model ───────────────────
//
// The timing model mimics synchronous RTL: each stage's evaluate() computes a
// staged ("next") value from committed ("current") state, and commit() latches
// next -> current at the cycle boundary. These primitives make that discipline
// the only way to express state — a same-cycle-visible mutation (a plain
// member written and read within one cycle, a hazard in real hardware) cannot
// be expressed by accident.
//
// Every state-holding member of a timing-model class is exactly one of:
//   - Reg<T>      a clock-edge-latched register (holds across cycles)
//   - PulseReg<T> a one-cycle pulse / command slot (defaults to T{} each
//                 cycle unless the producer explicitly stages a value)
//   - RegFifo<T>  a commit-disciplined FIFO
//   - Wire<T>     a combinational backward signal (no committed twin)
// plus plain members that are either config (const after construction) or
// sim-instrumentation (observational counters; annotated // sim-instrumentation).
//
// See resources/timing_discipline.md and resources/cpp_coding_standard.md.

// Non-template base so a stage can hold heterogeneous registers in one list
// (RegisteredStage) and drive seed/commit/reset uniformly.
class RegBase {
public:
    virtual ~RegBase() = default;
    virtual void seed() = 0;
    virtual void commit() = 0;
    virtual void reset() = 0;
};

// A clock-edge-latched register. evaluate() reads current() (committed) and
// stages the new value via set_next() / next_mut(); commit() latches it.
// seed() re-establishes next_ = current_ at the top of every tick so a stalled
// re-evaluated cycle (commit skipped) re-runs identically.
template <typename T>
class Reg : public RegBase {
public:
    Reg() = default;
    explicit Reg(const T& init) : current_(init), next_(init) {}

    // Committed read — the normal cross-cycle / cross-stage read.
    const T& current() const { return current_; }

    // current_mut() does not exist on this type and will not be added.
    // A register's Q output does not change between clock edges, so a
    // mid-cycle write to the committed slot has no synthesis analog. The
    // five patterns that previously needed an escape hatch are each
    // replaced by a hardware-faithful encoding:
    //   (1) Redirect-flush -> combinational gate at the consumer (mask its
    //       read of Q against the same redirect Wire).
    //   (2) Post-commit consumed-mark -> stage both the push and the
    //       pending-clear at evaluate; the per-warp instr_buffer.commit()
    //       latches both together.
    //   (3) Memoryless-consumer slots -> PulseReg<T>, whose commit()
    //       resets next_ to T{} after the flip. A cycle on which the
    //       producer is silent latches T{} into current_.
    //   (4) Deferred-claim dual-write -> Wire<bitset>; current_busy() ORs
    //       the committed flag with the same-cycle wire.
    //   (5) Test-hook dual-write -> tests call seed_next() before arming
    //       the staged slot.

    // Staged read. INTRA-STAGE self-reads only: a producer reading back a
    // value it staged earlier in this same evaluate(). A cross-module next()
    // read is a combinational-forward hazard — forbidden, lint-enforced.
    const T& next() const { return next_; }

    // Staged read-write, for in-place mutation of the staged value (container
    // push, struct-field assignment, counter decrement) without a whole-value
    // copy. Marks the register dirty unconditionally — it hands out a mutable
    // reference and cannot know whether the caller writes through it. A
    // read-only walk of the staged value must use next(), not next_mut(): the
    // difference is not cosmetic, it decides whether this register's copies
    // can be skipped (see the dirty_ member comment).
    T& next_mut() { dirty_ = true; return next_; }

    // Staged whole-value write.
    void set_next(const T& value) { dirty_ = true; next_ = value; }

    // next_ = current_  — top-of-tick reseed; idempotent. Skipped when clean:
    // the invariant below guarantees next_ already equals current_.
    void seed() override {
        GPU_SIM_REG_COUNT_SEED();
        GPU_SIM_REG_VERIFY_CLEAN();
        if (!dirty_) return;
        next_ = current_;
        dirty_ = false;
    }

    // current_ = next_  — cycle-boundary latch. Skipped when clean, same
    // reason; after the copy both slots are equal again, so the next seed()
    // is a no-op too.
    void commit() override {
        GPU_SIM_REG_COUNT_COMMIT();
        GPU_SIM_REG_VERIFY_CLEAN();
        if (!dirty_) return;
        current_ = next_;
        dirty_ = false;
    }

    // Reset BOTH slots so a post-reset evaluate() before the first seed()
    // never observes a stale staged value.
    void reset() override { current_ = T{}; next_ = T{}; dirty_ = false; }

    // Initialize BOTH slots to the same value — for constructor / reset paths
    // that need to size a Reg<std::vector<...>> or seed a non-default value
    // before any evaluate runs. Equivalent to `set_next(value); commit();`
    // but doesn't require a transient half-state.
    void initialize(const T& value) { current_ = value; next_ = value; dirty_ = false; }

private:
    T current_{};
    T next_{};

    // ── The one invariant this type maintains ────────────────────────────
    //   dirty_ == false  ⇒  next_ is value-equal to current_.
    // Every mutator preserves it: the two staged writes set it, the two
    // latches clear it after equalizing the slots, reset()/initialize()/the
    // constructors write both slots at once. current_ has no mutator at all
    // (see the current_mut() note above), which is what makes the invariant
    // checkable in one place.
    //
    // It buys the skip in seed()/commit(). A register nothing staged a write
    // to this cycle copies nothing, which is the common case: measured on
    // gpt2_block, 78% of the 173 seed/commit calls per simulated cycle were
    // clean, and three ~816-byte AddrGenFIFOEntry slots plus the MSHR vector
    // — written on under 4% of cycles — were a third of ALL copy traffic.
    // Configure with -DGPU_SIM_REG_VERIFY=ON to have every clean seed/commit
    // assert the invariant by comparison, and -DGPU_SIM_REG_STATS=ON for the
    // per-register census (sim/include/gpu_sim/timing/reg_stats.h).
    //
    // A stalled cycle still works: a stage whose commit_all() is gated off
    // (the writeback-stall freeze) leaves dirty_ set, so the next tick's
    // seed() performs the restoring copy and the re-evaluated cycle re-runs
    // identically.
    bool dirty_ = false;  // timing-naming-allow: Reg internal — the staged-write flag that IS this primitive's implementation (it cannot recursively wrap itself), not clocked state

#ifdef GPU_SIM_REG_STATS
    // Census state (see reg_stats.h). The counters key off the real dirty_
    // flag, so the table reports what this build actually skipped.
    reg_stats::TypeStats* stats_ = nullptr;  // sim-instrumentation

    reg_stats::TypeStats& stats() {
        if (stats_ == nullptr) {
            stats_ = &reg_stats::entry_for(typeid(T).name());
            stats_->instances++;
        }
        return *stats_;
    }
#endif
};

// A one-cycle pulse / command-slot register. Same shape as Reg<T> except:
//   - seed()   resets next_ to T{} (rather than copying current_).
//   - commit() resets next_ to T{} AFTER the current_ = next_ flip.
// The two resets together encode the pulse semantics: the producer must
// explicitly drive next_ every cycle it wants a value to latch; if it does
// nothing, the slot defaults to T{} at the next commit. The consumer reads
// current_ (the previously-latched pulse) and does NOT mutate it.
//
// The commit-time reset is what makes the type test-friendly: a test that
// does set_next() → commit() → evaluate() without calling seed() in between
// still observes the slot defaulting to T{} on the cycle after the commit,
// matching what TimingModel::tick() achieves in production via its seed
// phase. The seed() method remains for idempotent re-seeding on stalled
// re-evaluation (its effect is a no-op when commit() has just run, since
// commit already cleared next_).
//
// Use for: memoryless-consumer command slots where the producer's silence
// must mean "no command next cycle" — cache load_cmd_/store_cmd_, memory
// backend read_request_/write_request_, gather-buffer claim_request_. These
// previously used Reg<T> with an explicit current_mut().valid=false clear by
// the consumer and a tail-of-commit set_next(T{}) clear by the same consumer
// to keep the slot from re-latching; PulseReg encodes the same default-to-T{}
// semantics in the type and removes the need for either workaround.
//
// In hardware terms: a register whose D input has a multiplexer with a "no
// driver" default of T{} — the seed and commit resets model the multiplexer;
// the producer's set_next(v) is asserting the override.
template <typename T>
class PulseReg : public RegBase {
public:
    PulseReg() = default;
    explicit PulseReg(const T& init) : current_(init) {}

    // Committed read — the previously-latched pulse (T{} if no driver last
    // cycle). The normal read.
    const T& current() const { return current_; }

    // Staged read — INTRA-STAGE self-reads only, same discipline as Reg<T>.
    // The producer reads back what it has staged earlier in this evaluate.
    const T& next() const { return next_; }

    // Staged read-write, for in-place mutation of the staged value without a
    // whole-value copy.
    T& next_mut() { return next_; }

    // Staged whole-value write — the producer's "drive D" action.
    void set_next(const T& value) { next_ = value; }

    // next_ = T{}  — top-of-tick default-to-invalid. The producer must
    // re-assert to keep the slot non-default at the next commit. Idempotent.
    void seed() override { next_ = T{}; }

    // current_ = next_, then next_ = T{}  — cycle-boundary latch followed
    // by the default-to-invalid reset of the staged slot. The reset means
    // a subsequent commit() with no intervening set_next() latches T{},
    // encoding the pulse semantics directly in commit() and obviating any
    // need for a separately-invoked seed step.
    void commit() override { current_ = next_; next_ = T{}; }

    // Reset BOTH slots to T{}.
    void reset() override { current_ = T{}; next_ = T{}; }

    // Initialize BOTH slots to the same value — for constructor / reset paths
    // that need to seed a non-default value before any evaluate runs.
    void initialize(const T& value) { current_ = value; next_ = value; }

private:
    T current_{};
    T next_{};
};

// A commit-disciplined FIFO. evaluate() stages a push and/or one-or-more pop
// intents; commit() applies all staged pops then all staged pushes. The
// committed deque is the only state, so seed() is a no-op. Reads during
// evaluate() see start-of-cycle state.
//
// The pop side uses a uint32_t counter so cross-clock-domain consumers (the
// DRAM-clock stage that pops one chunk per ClockTick and may run N times per
// fabric cycle) can stage multiple pops per cycle. Same-clock callers that
// stage at most one pop per cycle see ordinary behavior — `stage_pop()`
// increments the counter from 0 → 1, `commit()` applies one head pop, then
// resets. The `pops_staged()` accessor lets a DRAM-clock-style consumer
// peek ahead into queue_[pops_staged()] when it has already staged N pops
// this cycle and needs to inspect the next not-yet-consumed entry before
// deciding to stage another.
//
// The push side uses a staging deque so producers that may push multiple
// values per cycle (the DRAMSim3 fabric-clock stage submitting one whole
// cache-line as chunks_per_line PendingChunks; the DRAM-clock stage's
// per-tick on_read_complete callbacks; the per-tick synthetic write-ack
// releases) can do so without a second primitive. Single-push callers
// (cache write_buffer_, CoalescingUnit, FixedLatencyMemory's evaluate-time
// drain) see byte-identical observable behavior — stage_push pushes onto
// the staging deque, commit applies in FIFO order. `pushes_staged()`
// returns the count and is the symmetric mirror of `pops_staged()`.
template <typename T>
class RegFifo : public RegBase {
public:
    // Committed reads — stable across the whole evaluate phase.
    const std::deque<T>& current() const { return queue_; }
    bool current_empty() const { return queue_.empty(); }
    std::size_t current_size() const { return queue_.size(); }
    const T& current_front() const { return queue_.front(); }

    // Stage a push / pop to be applied at commit().
    void stage_push(const T& value) { staged_pushes_.push_back(value); }
    void stage_pop() { ++pops_; }
    // How many pops have been staged this cycle. Used by multi-pop consumers
    // (e.g. the DRAM-clock stage) to peek at the next-to-pop entry via
    // queue_[pops_staged()] before deciding to stage another pop.
    std::uint32_t pops_staged() const { return pops_; }
    // How many pushes have been staged this cycle. Symmetric mirror of
    // pops_staged for the multi-push extension.
    std::size_t pushes_staged() const { return staged_pushes_.size(); }

    // Single-enqueue-port claim — first claimer this cycle wins. The producer
    // checks port_claimed() before staging a push.
    bool port_claimed() const { return port_claimed_; }
    void claim_port() { port_claimed_ = true; }

    void seed() override {
        // Re-establish "next == current" for the staging side, exactly as
        // Reg::seed() copies next_ = current_. On a normal cycle the previous
        // commit() already drained the staging (staged_pushes_ empty, pops_ 0,
        // port free), so this is a no-op. It matters only when the owning
        // stage SKIPPED its commit() the previous cycle -- the global
        // writeback-stall freeze, where a frozen unit early-returns from
        // commit() (spec sec 4.7). Without this, a push/pop staged in the
        // frozen cycle's evaluate() would survive uncommitted and re-stack on
        // the next re-evaluated cycle (the DivideUnit completion FIFO and the
        // TENSOR orchestrator FIFO both stage in evaluate() and freeze in
        // commit(), so the leak would breach their load-proof depth bounds).
        // Discarding it here makes a frozen cycle re-derive identically.
        staged_pushes_.clear();
        pops_ = 0;
        port_claimed_ = false;
    }

    void commit() override {
        std::uint32_t to_pop = pops_;
        if (to_pop > queue_.size()) to_pop = static_cast<std::uint32_t>(queue_.size());
        for (std::uint32_t i = 0; i < to_pop; ++i) queue_.pop_front();
        for (const auto& v : staged_pushes_) queue_.push_back(v);
        staged_pushes_.clear();
        pops_ = 0;
        port_claimed_ = false;
    }

    void reset() override {
        queue_.clear();
        staged_pushes_.clear();
        pops_ = 0;
        port_claimed_ = false;
    }

private:
    // RegFifo<T> implements the commit-disciplined FIFO primitive itself; these
    // fields ARE its register-shaped state, not state to be wrapped in another
    // register. Exempting them keeps the strict-compliance rule honest (the
    // primitive's implementation cannot recursively wrap itself).
    std::deque<T> queue_;          // timing-naming-allow: RegFifo internal — committed state
    std::deque<T> staged_pushes_;  // timing-naming-allow: RegFifo internal — staged push buffer
    std::uint32_t pops_ = 0;       // timing-naming-allow: RegFifo internal — staged pop counter
    bool port_claimed_ = false;    // timing-naming-allow: RegFifo internal — single-pusher port latch
};

// A combinational backward signal: asserted by a downstream stage during its
// evaluate(), read backward the same cycle by an upstream stage. It has no
// committed twin and no commit() — it is NOT a register. reset() is called at
// the top of the producing stage's evaluate(), re-establishing the default
// (de-asserted) value. The back-to-front evaluate sweep guarantees the
// producer drives the wire before any upstream consumer reads it.
template <typename T>
class Wire {
public:
    Wire() = default;
    explicit Wire(const T& default_value)
        : default_(default_value), value_(default_value) {}

    // Read the signal asserted this cycle (or the default if un-driven).
    const T& value() const { return value_; }

    // Assert the signal — called in the producer's evaluate().
    void drive(const T& value) { value_ = value; }

    // De-assert — called at the top of the producer's evaluate() and by the
    // owning stage's reset().
    void reset() { value_ = default_; }

private:
    T default_{};
    T value_{};
};

// Mixin for any timing-model class that owns Reg / RegFifo state. The class
// calls register_state(&r1, &r2, ...) once in its constructor body — the body
// runs after every member initializer, so member declaration order is
// irrelevant and there is no construction-order hazard. seed_all() /
// commit_all() / reset_all() then drive every registered primitive, so
// "forgot to seed/commit a newly added field" cannot happen.
//
// RegisteredStage-derived classes are non-copyable and non-movable: the
// registered pointers refer into this object. They live as direct members or
// behind a unique_ptr and are never copied.
class RegisteredStage {
public:
    RegisteredStage() = default;
    RegisteredStage(const RegisteredStage&) = delete;
    RegisteredStage& operator=(const RegisteredStage&) = delete;
    RegisteredStage(RegisteredStage&&) = delete;
    RegisteredStage& operator=(RegisteredStage&&) = delete;

    void seed_all()   { for (RegBase* r : regs_) r->seed(); }
    void commit_all() { for (RegBase* r : regs_) r->commit(); }
    void reset_all()  { for (RegBase* r : regs_) r->reset(); }

protected:
    ~RegisteredStage() = default;

    template <typename... Regs>
    void register_state(Regs*... regs) {
        (regs_.push_back(regs), ...);
    }

private:
    // The RegisteredStage mixin owns the enrolled-register list. It is itself
    // a primitive's implementation detail (the discipline rule's enforcement
    // mechanism), not state to be wrapped in another register.
    std::vector<RegBase*> regs_;   // timing-naming-allow: RegisteredStage internal — enrollment registry
};

} // namespace gpu_sim
