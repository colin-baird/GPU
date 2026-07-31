// lockstep_storms — the constrained-random stimulus generators the L3 lockstep
// TBs share.
//
// Each storm owns a piece of LEGALITY. Stimulus a storm can emit is, by
// construction, stimulus the DUT's documented port contract admits; and each
// storm re-checks what it emitted against the same rule before handing it over.
// The alternative -- a generator that can emit illegal stimulus and a DUT that
// is expected to cope -- does not report bugs, it reports arguments about whose
// fault a failure was.
//
// Every storm is seeded and consumes only its own engine: no wall clock, no
// shared global RNG, so a seed plus an iteration count names a run exactly.
#pragma once

#include <cstdint>
#include <functional>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace rtl_lockstep {

// ---------------------------------------------------------------------------
// Stall storm
//
// Random deassertion of the units' `tick_en` (i.e. assertion of the
// combinational `stall` freeze) at a configurable density and burst length.
// Both sides of a lockstep see the same freeze, so what this exercises is not
// "does the DUT stall" but "does the DUT resume identically" -- which is why
// burst length is a knob rather than a constant: a one-cycle freeze cannot
// straddle a pipeline stage, and a twelve-cycle one straddles several.
struct StallStormConfig {
    // Probability that an ordinary real cycle starts a freeze burst.
    double density = 0.0;
    // Probability that a real cycle the caller MARKED as a schedule event
    // starts one. This is the knob that turns "schedule jitter x stall
    // coincidence" from a hope into a guarantee: a TB marks the cycles whose
    // freeze it wants covered (a weight-run start, a tile seam, a commit
    // cycle) and the storm freezes those at this rate instead of at the
    // background rate.
    double event_density = 0.0;
    uint32_t min_burst = 1;
    uint32_t max_burst = 1;
};

class StallStorm {
public:
    // A default-constructed storm never freezes -- the zero-stall arm of a
    // sweep is a storm too, not a special case in the caller.
    StallStorm() = default;
    StallStorm(const StallStormConfig& config, uint32_t seed);

    // Marks the next freeze() decision as landing on a schedule event. The
    // mark is consumed by that decision whether or not it freezes.
    void mark_event() { event_pending_ = true; }

    // Decides one REAL cycle.
    bool freeze();

    uint64_t real_cycles() const { return real_cycles_; }
    uint64_t frozen_cycles() const { return frozen_cycles_; }
    uint64_t bursts() const { return bursts_; }
    uint32_t longest_burst() const { return longest_burst_; }

    // Throws std::logic_error if this storm emitted a freeze pattern its own
    // configuration forbids.
    void self_check() const;

private:
    StallStormConfig config_;
    std::mt19937 rng_{0};
    bool event_pending_ = false;
    uint32_t remaining_ = 0;
    uint32_t current_burst_ = 0;
    uint32_t longest_burst_ = 0;
    uint64_t real_cycles_ = 0;
    uint64_t frozen_cycles_ = 0;
    uint64_t bursts_ = 0;
};

// ---------------------------------------------------------------------------
// Arrival storm
//
// TENSOR op arrivals from mixed warps at random legal spacing. Warps matter at
// this boundary only through the row space they touch, so each warp is given
// its own band of TMEM rows: mixed-warp traffic is then visible to the unit as
// interleaved row streams rather than as a tag it never sees.
enum class ArrivalKind { TMMA, TMEMLD, TMEMZ };

struct Arrival {
    ArrivalKind kind = ArrivalKind::TMMA;
    // TMMA: the weight-stream start S (the activation run starts at S+1, and
    // for a TMEM-facing TB the accumulate beats start here). TMEMLD/TMEMZ:
    // the single cycle the op presents its overwrite.
    uint64_t start_cycle = 0;
    uint32_t warp = 0;
    uint32_t effective_row = 0;
    bool tmma_hi = false;
    // Seeded-operand-generator byte addresses (rtl_replay::generated_tile /
    // generated_tmemld_row) -- the values, like the L2 replays', come from the
    // oracle-fed generator rather than from the storm.
    uint32_t a_base = 0;
    uint32_t b_base = 0;
};

struct ArrivalStormConfig {
    uint32_t num_warps = 4;
    // Probability an arrival starts at the earliest cycle the port contract
    // allows (a fully abutting schedule).
    double back_to_back = 0.6;
    // Idle cycles inserted otherwise, drawn uniformly from [1, max_jitter].
    uint32_t max_jitter = 40;
    // Shares of the arrival stream that are overwrite ops rather than TMMA.
    double tmemld_share = 0.0;
    double tmemz_share = 0.0;
    // Row space TMMA tiles are placed in.
    uint32_t tmem_rows = 512;
    // Granularity of a TMMA's effective row. A drain walks array_dim
    // consecutive rows one per cycle, so two drains whose row ranges PARTIALLY
    // overlap can revisit a row far sooner than their start cycles are apart --
    // and tensor_mem.sv's accumulate pipe is interlock-free precisely because a
    // row never recurs sooner than the array's tile cadence. Quantizing the base
    // to the tile stride makes any two ranges identical or disjoint, so a shared
    // row recurs exactly as far apart as the two drains started.
    uint32_t row_align = 16;
    // Fraction of arrivals deliberately aimed past `tmem_rows` (spec 7.1's
    // clamp path: writes dropped, reads zero, op still completes).
    double clamp_share = 0.0;
    // Byte-address span the operand tile bases are drawn from.
    uint32_t operand_span = 0x4000;
    // Bytes one tile occupies in the scratchpad (spec 2.2 tile stride).
    uint32_t operand_stride = 0x100;
};

// The port contract, supplied by the TB: the earliest cycle an arrival of
// `kind` may start, given the arrival before it (nullptr for the first).
// Legality lives here -- the storm never emits a start before this rule allows,
// and generate() re-checks every start it emitted against the same rule.
using EarliestStartFn =
    std::function<uint64_t(const Arrival* previous, ArrivalKind kind)>;

class ArrivalStorm {
public:
    ArrivalStorm(const ArrivalStormConfig& config, EarliestStartFn earliest,
                 uint32_t seed);

    // Generates `count` arrivals, then re-checks every one against the
    // earliest-start rule. Throws std::logic_error if the check fails.
    std::vector<Arrival> generate(size_t count);

private:
    ArrivalStormConfig config_;
    EarliestStartFn earliest_;
    std::mt19937 rng_;
};

// ---------------------------------------------------------------------------
// Backpressure storm
//
// For an input port that can DENY: presents requests at a configurable density
// and, once denied, re-presents the SAME request unchanged until it is
// accepted. That hold-until-accepted discipline is the requester's half of
// every ready/valid contract in this tree (tensor_mem's `a_rd_holds`
// assumption is the shipped instance), so it belongs in the generator rather
// than in each TB.
struct BackpressureStormConfig {
    // Probability a cycle with nothing outstanding starts a new request.
    double request_density = 0.25;
    // A denial that never clears is a livelock, not backpressure: the storm
    // refuses to model one, so a DUT that stops granting is reported here
    // rather than as a mysteriously quiet run.
    uint32_t max_hold_cycles = 64;
};

template <typename Request>
class BackpressureStorm {
public:
    BackpressureStorm(const BackpressureStormConfig& config, uint32_t seed)
        : config_(config), rng_(seed) {
        if (config_.request_density < 0.0 || config_.request_density > 1.0) {
            throw std::invalid_argument(
                "backpressure storm: request_density must be in [0, 1]");
        }
        if (config_.max_hold_cycles == 0) {
            throw std::invalid_argument(
                "backpressure storm: max_hold_cycles must be at least 1");
        }
    }

    // Decides this cycle's request. `make` mints a fresh LEGAL request, or
    // nullopt when no legal request exists this cycle; it is consulted only
    // when the storm decides to START one, so a legality search that costs
    // something runs once per request rather than once per cycle. An
    // outstanding request is re-presented unchanged.
    const std::optional<Request>& next(
        const std::function<std::optional<Request>()>& make) {
        if (outstanding_.has_value()) {
            ++held_;
            if (held_ > config_.max_hold_cycles) {
                throw std::logic_error(
                    "backpressure storm: a request has been denied for " +
                    std::to_string(held_) +
                    " cycles, past max_hold_cycles -- the port has stopped "
                    "granting rather than backpressuring");
            }
            if (held_ > longest_hold_) longest_hold_ = held_;
            return outstanding_;
        }
        std::uniform_real_distribution<double> unif(0.0, 1.0);
        if (unif(rng_) < config_.request_density) {
            outstanding_ = make();
            if (outstanding_.has_value()) {
                ++requests_;
                held_ = 1;
                if (held_ > longest_hold_) longest_hold_ = held_;
            }
        }
        return outstanding_;
    }

    // Reports the port's answer to the request `next()` returned.
    void resolve(bool accepted) {
        if (!outstanding_.has_value()) return;
        if (accepted) {
            outstanding_.reset();
            held_ = 0;
        } else {
            ++denials_;
        }
    }

    bool outstanding() const { return outstanding_.has_value(); }
    uint64_t requests() const { return requests_; }
    uint64_t denials() const { return denials_; }
    uint32_t longest_hold() const { return longest_hold_; }

    void self_check() const {
        if (longest_hold_ > config_.max_hold_cycles) {
            throw std::logic_error(
                "backpressure storm: held a request past max_hold_cycles");
        }
        if (outstanding_.has_value()) {
            throw std::logic_error(
                "backpressure storm: a request was still outstanding when the "
                "run ended -- it was abandoned rather than accepted, which is "
                "the one thing a hold-until-accepted contract forbids");
        }
    }

private:
    BackpressureStormConfig config_;
    std::mt19937 rng_;
    std::optional<Request> outstanding_;
    uint32_t held_ = 0;
    uint32_t longest_hold_ = 0;
    uint64_t requests_ = 0;
    uint64_t denials_ = 0;
};

} // namespace rtl_lockstep
