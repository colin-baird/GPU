// ============================================================================
// gpt2_prefill_synth.h — deterministic synthetic-fixture generators shared by
// the synthetic-small modes of the GPT-2 prefill and decode benches.
//
// These write a distinctive-but-reproducible int8 weight / int32 constant image
// into DRAM AND fill a host-side mirror (so a C++ golden can be composed from
// the same numbers the device sees). They are TEST FIXTURE DATA generators, not
// model math — the actual per-stage arithmetic lives once in
// tests/common/gpt2_stage_goldens.h (namespace gpt2_golden). Sharing them keeps
// the two benches' synthetic configs bit-identical without copy-paste.
//
// Header-only, C++17. Names live in namespace gpt2_synth.
// ============================================================================
#ifndef GPT2_PREFILL_SYNTH_H
#define GPT2_PREFILL_SYNTH_H

#include "gpu_sim/functional/functional_model.h"

#include "gpt2_layout.h"

#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace gpt2_synth {

// ---- multi-SM weight placement --------------------------------------------
// A placed synthetic chain (--place-weights) takes its matmul weights -- the
// per-layer projections and the lm_head -- from HBM slice 1
// (GPT2_WEIGHT_SLICE_BASE) through one Slice1Alloc, and sizes its external
// memory with synth_memory_bytes(); every other image stays in the bench's
// own arena.
constexpr uint32_t kSynthPlacedWeightBytes = 16u << 20;
constexpr uint32_t kSynthPlacedMemoryBytes = GPT2_WEIGHT_SLICE_BASE + kSynthPlacedWeightBytes;

struct Slice1Alloc {
    uint32_t next = GPT2_WEIGHT_SLICE_BASE;
    uint32_t operator()(uint32_t bytes) {
        const uint32_t base = next;
        next += (bytes + 127u) & ~127u;
        if (next > kSynthPlacedMemoryBytes) {
            throw std::length_error("synth: placed weights overrun kSynthPlacedWeightBytes");
        }
        return base;
    }
};

// The external memory a synthetic chain needs: the SimConfig default, or
// enough to reach the placed weights.
inline uint32_t synth_memory_bytes(bool place_weights, uint32_t unplaced_bytes) {
    return place_weights ? kSynthPlacedMemoryBytes : unplaced_bytes;
}

using gpu_sim::FlatMemory;

// Distinctive per-index mix (bit-identical on both benches so goldens agree).
inline uint32_t sy_mix(uint32_t h) {
    h ^= h >> 15; h *= 0x85EBCA6Bu; h ^= h >> 13; h *= 0xC2B2AE35u; h ^= h >> 16;
    return h;
}
inline int8_t sy_i8(uint32_t seed) {
    return static_cast<int8_t>(static_cast<int32_t>(sy_mix(seed) % 255u) - 127);
}

// int8 weight image, row-major [in_f][out_f] directly (no transpose needed; the
// synth benches own the orientation). Writes DRAM + host mirror.
inline void gen_wt(FlatMemory& mem, uint32_t base, uint32_t in_f, uint32_t out_f,
                   uint32_t seed, std::vector<int8_t>& host) {
    host.resize(static_cast<size_t>(in_f) * out_f);
    for (uint32_t i = 0; i < in_f; ++i)
        for (uint32_t o = 0; o < out_f; ++o) {
            const int8_t w = sy_i8(seed + i * 131u + o * 977u);
            host[i * out_f + o] = w;
            mem.write8(base + i * out_f + o, static_cast<uint8_t>(w));
        }
}

// per-column requant multiplier M ~1e9 (positive int32).
inline void gen_M(FlatMemory& mem, uint32_t base, uint32_t n, uint32_t seed,
                  std::vector<int32_t>& host) {
    host.resize(n);
    for (uint32_t c = 0; c < n; ++c) {
        host[c] = static_cast<int32_t>(1000000000u + (sy_mix(seed ^ (c * 40503u)) % 800000000u));
        mem.write32(base + c * 4u, static_cast<uint32_t>(host[c]));
    }
}

// per-column int32 bias, small signed.
inline void gen_bias(FlatMemory& mem, uint32_t base, uint32_t n, uint32_t seed,
                     std::vector<int32_t>& host) {
    host.resize(n);
    for (uint32_t c = 0; c < n; ++c) {
        host[c] = static_cast<int32_t>(sy_mix(seed + c * 2654435761u) % 4001u) - 2000;
        mem.write32(base + c * 4u, static_cast<uint32_t>(host[c]));
    }
}

// LN per-channel Mln ~[0.0010,0.0030] folded to shift 30 (M < 2^30).
inline void gen_lnmln(FlatMemory& mem, uint32_t base, uint32_t d_model, uint32_t seed,
                      std::vector<int32_t>& host) {
    host.resize(d_model);
    for (uint32_t c = 0; c < d_model; ++c) {
        const double m = 0.0010 + 0.0020 * (static_cast<double>(sy_mix(seed + c) % 1000u) / 1000.0);
        host[c] = static_cast<int32_t>(std::llround(m * static_cast<double>(1u << 30)));
        mem.write32(base + c * 4u, static_cast<uint32_t>(host[c]));
    }
}

// LN per-channel beta (bq), small signed.
inline void gen_lnbq(FlatMemory& mem, uint32_t base, uint32_t d_model, uint32_t seed,
                     std::vector<int32_t>& host) {
    host.resize(d_model);
    for (uint32_t c = 0; c < d_model; ++c) {
        host[c] = static_cast<int32_t>(sy_mix(seed + c * 40503u) % 61u) - 30;
        mem.write32(base + c * 4u, static_cast<uint32_t>(host[c]));
    }
}

}  // namespace gpt2_synth

#endif  // GPT2_PREFILL_SYNTH_H
