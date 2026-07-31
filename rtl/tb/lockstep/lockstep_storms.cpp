#include "lockstep_storms.h"

#include <algorithm>

namespace rtl_lockstep {

// ---- stall storm ----------------------------------------------------------

StallStorm::StallStorm(const StallStormConfig& config, uint32_t seed)
    : config_(config), rng_(seed) {
    if (config_.density < 0.0 || config_.density >= 1.0) {
        throw std::invalid_argument(
            "stall storm: density must be in [0, 1) -- a storm that can freeze "
            "every cycle makes no progress");
    }
    if (config_.event_density < 0.0 || config_.event_density > 1.0) {
        throw std::invalid_argument("stall storm: event_density must be in [0, 1]");
    }
    if (config_.min_burst == 0) {
        throw std::invalid_argument("stall storm: min_burst must be at least 1");
    }
    if (config_.max_burst < config_.min_burst) {
        throw std::invalid_argument(
            "stall storm: max_burst must be at least min_burst");
    }
}

bool StallStorm::freeze() {
    ++real_cycles_;
    const bool event = event_pending_;
    event_pending_ = false;

    if (remaining_ == 0) {
        std::uniform_real_distribution<double> unif(0.0, 1.0);
        const double threshold = event ? config_.event_density : config_.density;
        if (threshold > 0.0 && unif(rng_) < threshold) {
            std::uniform_int_distribution<uint32_t> burst(config_.min_burst,
                                                          config_.max_burst);
            remaining_ = burst(rng_);
            current_burst_ = 0;
            ++bursts_;
        }
    }
    if (remaining_ == 0) {
        return false;
    }
    --remaining_;
    ++current_burst_;
    ++frozen_cycles_;
    longest_burst_ = std::max(longest_burst_, current_burst_);
    return true;
}

void StallStorm::self_check() const {
    if (longest_burst_ > config_.max_burst) {
        throw std::logic_error(
            "stall storm: emitted a freeze burst of " +
            std::to_string(longest_burst_) + " cycles, past max_burst");
    }
    if (real_cycles_ > 0 && frozen_cycles_ == real_cycles_) {
        throw std::logic_error(
            "stall storm: froze every real cycle -- the run made no progress");
    }
}

// ---- arrival storm --------------------------------------------------------

ArrivalStorm::ArrivalStorm(const ArrivalStormConfig& config,
                           EarliestStartFn earliest, uint32_t seed)
    : config_(config), earliest_(std::move(earliest)), rng_(seed) {
    if (config_.num_warps == 0) {
        throw std::invalid_argument("arrival storm: num_warps must be at least 1");
    }
    if (config_.tmem_rows == 0) {
        throw std::invalid_argument("arrival storm: tmem_rows must be nonzero");
    }
    if (config_.back_to_back < 0.0 || config_.back_to_back > 1.0) {
        throw std::invalid_argument("arrival storm: back_to_back must be in [0, 1]");
    }
    if (config_.tmemld_share < 0.0 || config_.tmemz_share < 0.0 ||
        config_.tmemld_share + config_.tmemz_share > 1.0) {
        throw std::invalid_argument(
            "arrival storm: the overwrite shares must be nonnegative and sum to "
            "at most 1");
    }
    if (config_.clamp_share < 0.0 || config_.clamp_share > 1.0) {
        throw std::invalid_argument("arrival storm: clamp_share must be in [0, 1]");
    }
    if (!earliest_) {
        throw std::invalid_argument(
            "arrival storm: an earliest-start rule is required -- it is where "
            "the port contract lives");
    }
    if (config_.row_align == 0) {
        throw std::invalid_argument("arrival storm: row_align must be at least 1");
    }
    // A tile spans array_dim consecutive rows from its base, and both the row
    // band arithmetic below and the clamp draw assume a band wider than that.
    const uint32_t band = config_.tmem_rows / config_.num_warps;
    if (band < 32 || band % config_.row_align != 0) {
        throw std::invalid_argument(
            "arrival storm: tmem_rows / num_warps must be a multiple of "
            "row_align and wider than one tile");
    }
}

std::vector<Arrival> ArrivalStorm::generate(size_t count) {
    std::uniform_real_distribution<double> unif(0.0, 1.0);
    std::uniform_int_distribution<uint32_t> warp_pick(0, config_.num_warps - 1);
    std::uniform_int_distribution<uint32_t> jitter_pick(
        1, config_.max_jitter == 0 ? 1 : config_.max_jitter);

    const uint32_t band = config_.tmem_rows / config_.num_warps;
    const uint32_t tiles_per_span =
        config_.operand_span / config_.operand_stride;
    std::uniform_int_distribution<uint32_t> tile_pick(
        0, tiles_per_span == 0 ? 0 : tiles_per_span - 1);

    std::vector<Arrival> arrivals;
    arrivals.reserve(count);

    for (size_t i = 0; i < count; ++i) {
        Arrival arrival;
        const double kind_draw = unif(rng_);
        if (kind_draw < config_.tmemld_share) {
            arrival.kind = ArrivalKind::TMEMLD;
        } else if (kind_draw < config_.tmemld_share + config_.tmemz_share) {
            arrival.kind = ArrivalKind::TMEMZ;
        } else {
            arrival.kind = ArrivalKind::TMMA;
        }
        arrival.warp = warp_pick(rng_);

        // Each warp owns a row band, so mixed-warp traffic reaches the unit as
        // interleaved row streams. Bases are quantized to row_align, so two
        // drains either share a range exactly (the chained-accumulate case) or
        // do not touch at all.
        const uint32_t band_base = arrival.warp * band;
        std::uniform_int_distribution<uint32_t> slot_pick(
            0, band / config_.row_align - 1);
        if (unif(rng_) < config_.clamp_share) {
            // Past the row space entirely: the clamp path. Kept inside the
            // 12-bit row port, whose wrap policy the spec does not pin.
            const uint32_t clamp_slots =
                ((1u << 12) - 16 - config_.tmem_rows) / config_.row_align;
            std::uniform_int_distribution<uint32_t> clamp_pick(0, clamp_slots - 1);
            arrival.effective_row =
                config_.tmem_rows + clamp_pick(rng_) * config_.row_align;
        } else {
            arrival.effective_row =
                band_base + slot_pick(rng_) * config_.row_align;
        }
        arrival.tmma_hi = unif(rng_) < 0.5;
        arrival.a_base = tile_pick(rng_) * config_.operand_stride;
        arrival.b_base = tile_pick(rng_) * config_.operand_stride;

        const Arrival* previous = arrivals.empty() ? nullptr : &arrivals.back();
        uint64_t start = earliest_(previous, arrival.kind);
        if (unif(rng_) >= config_.back_to_back) {
            start += jitter_pick(rng_);
        }
        arrival.start_cycle = start;
        arrivals.push_back(arrival);
    }

    // Re-check every emitted start against the rule that produced it. The two
    // can only disagree if the generation path grew a shortcut, which is
    // exactly the failure this catches.
    for (size_t i = 0; i < arrivals.size(); ++i) {
        const Arrival* previous = i == 0 ? nullptr : &arrivals[i - 1];
        const uint64_t floor = earliest_(previous, arrivals[i].kind);
        if (arrivals[i].start_cycle < floor) {
            throw std::logic_error(
                "arrival storm: arrival " + std::to_string(i) + " starts at " +
                std::to_string(arrivals[i].start_cycle) +
                ", before the earliest legal start " + std::to_string(floor));
        }
    }

    // The row-recurrence rule the quantization exists to provide: two drains
    // over the same rows must be at least a full tile apart, because a drain
    // walks its rows one per cycle and the consumer's accumulate pipe is
    // interlock-free on exactly that assumption.
    for (size_t i = 0; i < arrivals.size(); ++i) {
        if (arrivals[i].kind != ArrivalKind::TMMA) continue;
        for (size_t j = i + 1; j < arrivals.size(); ++j) {
            if (arrivals[j].kind != ArrivalKind::TMMA) continue;
            if (arrivals[j].effective_row != arrivals[i].effective_row) continue;
            const uint64_t gap =
                arrivals[j].start_cycle - arrivals[i].start_cycle;
            if (gap < config_.row_align) {
                throw std::logic_error(
                    "arrival storm: drains " + std::to_string(i) + " and " +
                    std::to_string(j) + " revisit row " +
                    std::to_string(arrivals[i].effective_row) + " only " +
                    std::to_string(gap) + " cycles apart");
            }
        }
    }
    return arrivals;
}

} // namespace rtl_lockstep
