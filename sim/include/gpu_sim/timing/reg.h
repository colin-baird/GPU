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

// True when the two values are byte-identical. Shapes it cannot compare
// without an operator== report "not equal".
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

// True when same_value() actually compares; the verifier asserts only on
// these. A partial specialization because a `||` over `typename
// T::value_type` would instantiate the missing member type for scalar T.
template <typename T, bool = is_seq_container_v<T>>
struct comparable : std::bool_constant<std::is_trivially_copyable_v<T>> {};
template <typename T>
struct comparable<T, true>
    : std::bool_constant<std::is_trivially_copyable_v<typename T::value_type>> {};
template <typename T> inline constexpr bool is_comparable_v = comparable<T>::value;

} // namespace reg_measure
#endif

#ifdef GPU_SIM_REG_STATS
// `bytes_moved` counts what a copy-always Reg<T> would move;
// `bytes_moved_armed` counts what the dirty-flag skip actually moves.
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
// Assert `!dirty_ ⇒ next_ == current_` on every clean seed and commit, for
// every type same_value() can compare. A full compare per clean call;
// measurement builds only.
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

// State primitives for the timing model. evaluate() computes a staged
// ("next") value from committed ("current") state and commit() latches it at
// the cycle boundary, so a same-cycle-visible mutation cannot be expressed by
// accident. Every state member of a timing-model class is one of:
//   - Reg<T>      a clock-edge register
//   - PulseReg<T> a one-cycle command slot that defaults to T{}
//   - RegFifo<T>  a commit-disciplined FIFO
//   - Wire<T>     a combinational backward signal (no committed twin)
// or a plain config member, or one annotated
// sim-instrumentation. A stage the writeback stall (spec §4.7) freezes skips
// commit(); the next seed() makes the re-evaluated cycle re-run identically.
// Rules: resources/timing_discipline.md, resources/cpp_coding_standard.md.

// Non-template base so a stage can hold heterogeneous registers in one list
// (RegisteredStage) and drive seed/commit/reset uniformly.
class RegBase {
public:
    virtual ~RegBase() = default;
    virtual void seed() = 0;
    virtual void commit() = 0;
    virtual void reset() = 0;
};

// A clock-edge register. evaluate() reads current() and stages via
// set_next() / next_mut(); commit() latches; seed() restores next_ = current_
// at the top of every tick.
template <typename T>
class Reg : public RegBase {
public:
    Reg() = default;
    explicit Reg(const T& init) : current_(init), next_(init) {}

    // Committed read — the normal cross-cycle / cross-stage read.
    const T& current() const { return current_; }

    // No current_mut(): a mid-cycle write to Q has no synthesis analog; the
    // encodings that replace it are in resources/timing_discipline.md
    // § State primitives.

    // Staged read, for a producer reading back what it staged earlier in the
    // same evaluate(). A cross-module next() read is forbidden (lint-enforced).
    const T& next() const { return next_; }

    // Staged read-write for in-place mutation. Always marks the register
    // dirty, so a read-only walk of the staged value uses next() instead.
    T& next_mut() { dirty_ = true; return next_; }

    // Staged whole-value write.
    void set_next(const T& value) { dirty_ = true; next_ = value; }

    // next_ = current_; skipped when clean (see dirty_).
    void seed() override {
        GPU_SIM_REG_COUNT_SEED();
        GPU_SIM_REG_VERIFY_CLEAN();
        if (!dirty_) return;
        next_ = current_;
        dirty_ = false;
    }

    // current_ = next_; skipped when clean (see dirty_).
    void commit() override {
        GPU_SIM_REG_COUNT_COMMIT();
        GPU_SIM_REG_VERIFY_CLEAN();
        if (!dirty_) return;
        current_ = next_;
        dirty_ = false;
    }

    // Resets both slots so an evaluate() before the first seed() sees no
    // stale staged value.
    void reset() override { current_ = T{}; next_ = T{}; dirty_ = false; }

    // Sets both slots to `value`, for constructor / reset paths that size a
    // container or need a non-default value before any evaluate().
    void initialize(const T& value) { current_ = value; next_ = value; dirty_ = false; }

private:
    T current_{};
    T next_{};

    // Invariant: !dirty_ ⇒ next_ == current_, which licenses the skip in
    // seed() / commit(). Staged writes set it; the latches, reset() and
    // initialize() equalize the slots and clear it; current_ has no mutator.
    // A frozen commit leaves it set, so the next seed() restores.
    // GPU_SIM_REG_VERIFY checks the invariant on every clean call.
    bool dirty_ = false;  // timing-naming-allow: Reg internal staged-write flag, not clocked state

#ifdef GPU_SIM_REG_STATS
    // Census state (reg_stats.h), keyed off the real dirty_ flag.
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

// A one-cycle command slot: a register whose D input defaults to T{} when no
// producer drives it. Same shape as Reg<T> except seed() resets next_ to T{}
// and commit() resets next_ to T{} after the flip, so the producer must drive
// every cycle it wants a value latched and silence latches T{}. The commit
// reset gives the same result without an intervening seed(), as unit tests
// rely on; seed() discards a frozen cycle's staged value. Use for
// memoryless-consumer slots where silence means "no command next cycle".
template <typename T>
class PulseReg : public RegBase {
public:
    PulseReg() = default;
    explicit PulseReg(const T& init) : current_(init) {}

    // The pulse latched last cycle (T{} if nothing drove it).
    const T& current() const { return current_; }

    // Staged read — intra-stage self-reads only, as Reg<T>::next().
    const T& next() const { return next_; }

    // Staged read-write for in-place mutation.
    T& next_mut() { return next_; }

    void set_next(const T& value) { next_ = value; }

    void seed() override { next_ = T{}; }

    void commit() override { current_ = next_; next_ = T{}; }

    void reset() override { current_ = T{}; next_ = T{}; }

    void initialize(const T& value) { current_ = value; next_ = value; }

private:
    T current_{};
    T next_{};
};

// A commit-disciplined FIFO. evaluate() stages pushes and pops; commit()
// applies all staged pops, then all staged pushes in order. Reads during
// evaluate() see start-of-cycle state. Pops are a counter and pushes a
// staging deque, so a consumer or producer in a faster clock domain (the
// DRAMSim3 DRAM-clock stage) may stage several per cycle; a multi-pop
// consumer peeks at current()[pops_staged()] before staging another.
// seed() discards anything staged and frees the enqueue port.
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
    // Pops staged this cycle.
    std::uint32_t pops_staged() const { return pops_; }
    // Pushes staged this cycle.
    std::size_t pushes_staged() const { return staged_pushes_.size(); }

    // Single-enqueue-port claim — first claimer this cycle wins. The producer
    // checks port_claimed() before staging a push.
    bool port_claimed() const { return port_claimed_; }
    void claim_port() { port_claimed_ = true; }

    void seed() override {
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
    std::deque<T> queue_;          // timing-naming-allow: RegFifo internal — committed state
    std::deque<T> staged_pushes_;  // timing-naming-allow: RegFifo internal — staged push buffer
    std::uint32_t pops_ = 0;       // timing-naming-allow: RegFifo internal — staged pop counter
    bool port_claimed_ = false;    // timing-naming-allow: RegFifo internal — enqueue port latch
};

// A combinational backward signal: driven by a downstream stage during its
// evaluate() and read the same cycle by an upstream stage; not a register.
// reset() restores the default once per cycle, at the point each Wire's
// declaration names (resources/timing_discipline.md). The back-to-front
// evaluate sweep runs the producer before any upstream consumer.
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

    // De-assert to the default.
    void reset() { value_ = default_; }

private:
    T default_{};
    T value_{};
};

// Mixin for a timing-model class that owns Reg / PulseReg / RegFifo state.
// The class calls register_state(&r1, &r2, ...) once in its constructor body;
// seed_all() / reset_all() drive every enrolled primitive, commit_all() the
// gated ones. register_state(Ungated{}, ...) enrolls state outside the
// writeback-stall freeze (spec §4.7), which commit_ungated() latches.
// Non-copyable and non-movable: the enrolled pointers refer into this object.
class RegisteredStage {
public:
    RegisteredStage() = default;
    RegisteredStage(const RegisteredStage&) = delete;
    RegisteredStage& operator=(const RegisteredStage&) = delete;
    RegisteredStage(RegisteredStage&&) = delete;
    RegisteredStage& operator=(RegisteredStage&&) = delete;

    void seed_all() {
        for (RegBase* r : regs_.gated) r->seed();
        for (RegBase* r : regs_.ungated) r->seed();
    }
    void commit_all()     { for (RegBase* r : regs_.gated) r->commit(); }
    void commit_ungated() { for (RegBase* r : regs_.ungated) r->commit(); }
    void reset_all() {
        for (RegBase* r : regs_.gated) r->reset();
        for (RegBase* r : regs_.ungated) r->reset();
    }

protected:
    ~RegisteredStage() = default;

    struct Ungated {};

    template <typename... Regs>
    void register_state(Regs*... regs) {
        (regs_.gated.push_back(regs), ...);
    }

    template <typename... Regs>
    void register_state(Ungated, Regs*... regs) {
        (regs_.ungated.push_back(regs), ...);
    }

private:
    struct Registry {
        std::vector<RegBase*> gated;
        std::vector<RegBase*> ungated;
    };
    Registry regs_;   // timing-naming-allow: RegisteredStage internal registry
};

} // namespace gpu_sim
