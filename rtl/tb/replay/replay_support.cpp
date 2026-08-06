#include "replay_support.h"

#include "gpu_sim/isa.h"

#include <algorithm>
#include <cstdlib>
#include <iostream>
#include <stdexcept>

namespace rtl_replay {

// ---- time base ------------------------------------------------------------

ReplayTimeBase::ReplayTimeBase(uint64_t anchor_real, uint64_t anchor_logical,
                               const std::vector<uint64_t>& stalls)
    : anchor_real_(anchor_real), anchor_logical_(anchor_logical),
      stalls_(stalls) {
    std::sort(stalls_.begin(), stalls_.end());
    stalls_.erase(std::unique(stalls_.begin(), stalls_.end()), stalls_.end());
    // The anchor is the first EVALUATED cycle, so it is by definition not a
    // frozen one; a capture claiming otherwise is self-contradictory.
    if (frozen(anchor_real_)) {
        throw std::invalid_argument(
            "boundary trace anchors logical time on a cycle it also records "
            "as frozen");
    }
    real_of_logical_.push_back(anchor_real_);
    next_stall_ = static_cast<size_t>(
        std::lower_bound(stalls_.begin(), stalls_.end(), anchor_real_ + 1) -
        stalls_.begin());
}

bool ReplayTimeBase::frozen(uint64_t real) const {
    return std::binary_search(stalls_.begin(), stalls_.end(), real);
}

void ReplayTimeBase::extend_to(uint64_t logical) const {
    const size_t want = static_cast<size_t>(logical - anchor_logical_) + 1;
    uint64_t real = real_of_logical_.back();
    while (real_of_logical_.size() < want) {
        ++real;
        // A frozen real cycle spends no logical time, so skip the whole run of
        // them: this is the "+ stalls_before(L)" term, accumulated in step.
        while (next_stall_ < stalls_.size() && stalls_[next_stall_] == real) {
            ++next_stall_;
            ++real;
        }
        real_of_logical_.push_back(real);
    }
}

uint64_t ReplayTimeBase::real_of(uint64_t logical) const {
    if (logical < anchor_logical_) {
        throw std::out_of_range(
            "boundary trace references a logical cycle before its anchor");
    }
    extend_to(logical);
    return real_of_logical_[static_cast<size_t>(logical - anchor_logical_)];
}

// ---- seeded operand generator ---------------------------------------------

uint8_t generated_byte(uint32_t seed, uint32_t address) {
    // A fixed 32-bit finalizer over (address, seed). Cheap, deterministic, and
    // avalanche-y enough that a one-byte address slip changes the byte -- which
    // is what makes an addressing bug in either the DUT feed or the oracle feed
    // visible as a value divergence.
    uint32_t x = address * 0x9E3779B9u + seed;
    x ^= x >> 16;
    x *= 0x7FEB352Du;
    x ^= x >> 15;
    x *= 0x846CA68Bu;
    x ^= x >> 16;
    return static_cast<uint8_t>(x & 0xFFu);
}

Tile8 generated_tile(uint32_t seed, uint32_t base) {
    Tile8 tile{};
    for (uint32_t r = 0; r < gpu_sim::TENSOR_ARRAY_DIM; ++r) {
        const uint32_t row_addr = gpu_sim::isa::tensor_tile_row_addr(base, r);
        for (uint32_t c = 0; c < gpu_sim::TENSOR_ARRAY_DIM; ++c) {
            tile[r][c] = static_cast<int8_t>(generated_byte(seed, row_addr + c));
        }
    }
    return tile;
}

std::array<uint32_t, gpu_sim::TMEM_BANKS> generated_tmemld_row(uint32_t seed,
                                                               uint32_t base) {
    std::array<uint32_t, gpu_sim::TMEM_BANKS> words{};
    for (uint32_t c = 0; c < gpu_sim::TMEM_BANKS; ++c) {
        uint32_t word = 0;
        for (uint32_t b = 0; b < 4; ++b) {
            word |= static_cast<uint32_t>(generated_byte(seed, base + 4 * c + b))
                    << (8 * b);
        }
        words[c] = word;
    }
    return words;
}

// ---- tensor_array output-row unpacking ------------------------------------

std::array<int32_t, gpu_sim::TENSOR_ARRAY_DIM>
unpack_array_out_row(const uint32_t* words) {
    std::array<int32_t, gpu_sim::TENSOR_ARRAY_DIM> lanes{};
    for (int lane = 0; lane < static_cast<int>(gpu_sim::TENSOR_ARRAY_DIM);
         ++lane) {
        const int lo = lane * TENSOR_ARRAY_PSUM_W;
        const int word = lo / 32;
        const int offset = lo % 32;
        uint32_t raw = words[word] >> offset;
        if (offset + TENSOR_ARRAY_PSUM_W > 32) {
            // The lane straddles a word boundary; offset > 0 there, so the
            // complementary shift is never a shift by the word width.
            raw |= words[word + 1] << (32 - offset);
        }
        raw &= (1u << TENSOR_ARRAY_PSUM_W) - 1u;
        int32_t value = static_cast<int32_t>(raw);
        if ((raw & (1u << (TENSOR_ARRAY_PSUM_W - 1))) != 0) {
            value -= 1 << TENSOR_ARRAY_PSUM_W;
        }
        lanes[lane] = value;
    }
    return lanes;
}

// ---- divergence reporting -------------------------------------------------

int report_divergence(const Divergence& divergence) {
    std::cout << "DIVERGENCE real_cycle=" << divergence.real_cycle
              << " logical_cycle=" << divergence.logical_cycle
              << " signal=" << divergence.signal
              << " expected=" << divergence.expected
              << " got=" << divergence.got << "\n";
    std::cout.flush();
    return 1;
}

// ---- command line ---------------------------------------------------------

namespace {

uint64_t parse_u64_arg(const std::string& name, const std::string& value) {
    try {
        return std::stoull(value, nullptr, 0);
    } catch (const std::exception&) {
        throw std::invalid_argument("invalid value for " + name + ": " + value);
    }
}

Mutation parse_mutation(const std::string& value) {
    if (value == "none") return Mutation::NONE;
    if (value == "operand-bit") return Mutation::OPERAND_BIT;
    if (value == "beat-shift") return Mutation::BEAT_SHIFT;
    if (value == "write-swap") return Mutation::WRITE_SWAP;
    throw std::invalid_argument(
        "unknown --mutate id '" + value +
        "' (want none, operand-bit, beat-shift, or write-swap)");
}

} // namespace

ReplayOptions parse_replay_options(int argc, char** argv,
                                   const char* program_description) {
    ReplayOptions options;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--help") {
            std::cerr << program_description << "\n"
                      << "Usage: " << argv[0] << " --trace=<path>"
                      << " [--seed=<n>] [--max-records=<n>]"
                      << " [--mutate=<none|operand-bit|beat-shift|write-swap>]"
                      << "\n";
            std::exit(0);
        } else if (arg.rfind("--trace=", 0) == 0) {
            options.trace_path = arg.substr(8);
        } else if (arg.rfind("--seed=", 0) == 0) {
            options.seed =
                static_cast<uint32_t>(parse_u64_arg("--seed", arg.substr(7)));
        } else if (arg.rfind("--max-records=", 0) == 0) {
            options.max_records = parse_u64_arg("--max-records", arg.substr(14));
        } else if (arg.rfind("--mutate=", 0) == 0) {
            options.mutation = parse_mutation(arg.substr(9));
        } else {
            throw std::invalid_argument("unknown argument: " + arg);
        }
    }
    if (options.trace_path.empty()) {
        throw std::invalid_argument("--trace=<path> is required");
    }
    return options;
}

} // namespace rtl_replay
