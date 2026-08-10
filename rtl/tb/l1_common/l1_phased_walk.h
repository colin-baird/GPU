// l1_phased_walk.h — the L1 line port's FIXED-PHASE QUARTER WALK, mirrored in
// C++ for the testbenches that have to know an operation's beat schedule
// (spec §5.3 *Beat formation is a fixed phased walk*; the timing model's
// `l1_fixed_phase_beat_count` in sim/src/timing/coalescing_unit.cpp computes
// the same count from the same inputs).
//
// THE WALK, restated from the spec so nothing here is derived from observed
// RTL behavior:
//
//   - The warp's LANES are partitioned into fixed PHASES of `beat_lanes`
//     contiguous lanes: phase p is lanes p*beat_lanes .. +beat_lanes-1. The
//     partition is hardwired; lanes are never repacked.
//   - A lane's QUARTER is the top two bits of its byte offset within the line,
//     `off[6:5]` at the 128-byte line — four contiguous 32-byte quarters.
//   - The walk visits PHASES IN ASCENDING ORDER and, within a phase, one beat
//     per quarter that phase's ACTIVE lanes touch, IN ASCENDING QUARTER ORDER.
//     Both orders are normative: they fix which beat's product a §5.2-undefined
//     byte ends up holding.
//   - A beat SERVES exactly (that phase's lanes) AND (active) AND (in the
//     quarter this beat serves).
//   - A phase whose active lanes are empty, or lie in a single quarter, costs
//     exactly ONE beat — there is no early exit — so
//
//         N = SUM over phases p of max(1, quarters phase p touches),
//         N in [phases, phases * QUARTERS].
//
//   - IDENTITY PRESENCE (a FILL, and every operation at the unbanked port
//     shape) replaces the presence matrix with phase p -> quarter p: exactly
//     one beat per phase, no lane-mask dependence at all.
//
// A beat's SERVED LANE SET is the whole of what a consumer needs: a served
// lane's named bytes lie inside the beat's quarter by construction, so a
// scatter beat's expected byte enables are exactly the union of its served
// lanes' bytes and a gather beat writes exactly its served lanes' result
// slots. The quarter id is carried alongside for diagnostics only.
#ifndef RTL_TB_L1_COMMON_L1_PHASED_WALK_H_
#define RTL_TB_L1_COMMON_L1_PHASED_WALK_H_

#include <array>
#include <cstdint>

namespace l1walk {

constexpr int kLanes = 32;
constexpr int kQuarters = 4;
constexpr int kQuarterSelW = 2;
// $clog2(LINE_BYTES) at the 128-byte line: the width of a per-lane byte offset.
constexpr int kOffW = 7;
// The most beats any legal shape can produce: one phase per lane, each spanning
// every quarter, is far beyond any shipped geometry and bounds the storage.
constexpr int kMaxBeats = kLanes * kQuarters;

// A lane's quarter id, `off[6:5]`.
inline int lane_quarter(uint32_t off) {
    return static_cast<int>((off >> (kOffW - kQuarterSelW)) &
                            static_cast<uint32_t>(kQuarters - 1));
}

struct Beat {
    int phase = 0;
    // The quarter this beat serves, or -1 for an EMPTY phase's idle beat, or
    // -2 when the port spans the whole line (the unbanked shape) and no quarter
    // confinement applies.
    int quarter = -1;
    // Lane bitmask over the whole warp: this phase's lanes that are active and
    // lie in the served quarter.
    uint32_t served = 0;
};

// The beat schedule of one operation. Fixed storage, no allocation: it is built
// once per operation and consulted on every cycle of a scenario.
struct Walk {
    int n = 0;
    std::array<Beat, kMaxBeats> beat{};

    const Beat& operator[](int i) const {
        return beat[static_cast<size_t>(i)];
    }
};

// `banked`   — the §5.3 quarter walk. False selects the unconditional
//              one-beat-per-phase port, where a beat spans the whole line.
// `identity` — identity presence regardless of the lane mask: a FILL, whose
//              command carries no lane mask worth the name and which installs
//              the whole line in exactly `phases` beats.
inline Walk phased_walk(const std::array<uint32_t, kLanes>& off, uint32_t mask,
                        int beat_lanes, bool banked, bool identity) {
    Walk w;
    const int phases = kLanes / beat_lanes;
    for (int p = 0; p < phases; p++) {
        const int base = p * beat_lanes;
        uint32_t act = 0;
        for (int i = 0; i < beat_lanes; i++) {
            const int lane = base + i;
            if (((mask >> lane) & 1u) != 0u) {
                act |= 1u << lane;
            }
        }
        if (!banked || identity) {
            Beat b;
            b.phase = p;
            if (banked) {
                // Phase p serves quarter p, and the serve mask still drops the
                // lanes that quarter does not hold.
                b.quarter = p % kQuarters;
                for (int i = 0; i < beat_lanes; i++) {
                    const int lane = base + i;
                    if (((act >> lane) & 1u) != 0u &&
                        lane_quarter(off[static_cast<size_t>(lane)]) ==
                            b.quarter) {
                        b.served |= 1u << lane;
                    }
                }
            } else {
                // The whole line is in reach, so every active lane of the phase
                // is served by its one beat.
                b.quarter = -2;
                b.served = act;
            }
            w.beat[static_cast<size_t>(w.n++)] = b;
            continue;
        }
        uint32_t touched = 0;
        for (int i = 0; i < beat_lanes; i++) {
            const int lane = base + i;
            if (((act >> lane) & 1u) != 0u) {
                touched |= 1u
                           << lane_quarter(off[static_cast<size_t>(lane)]);
            }
        }
        if (touched == 0u) {
            Beat b;
            b.phase = p;
            b.quarter = -1;
            b.served = 0;
            w.beat[static_cast<size_t>(w.n++)] = b;
            continue;
        }
        for (int q = 0; q < kQuarters; q++) {
            if (((touched >> q) & 1u) == 0u) continue;
            Beat b;
            b.phase = p;
            b.quarter = q;
            for (int i = 0; i < beat_lanes; i++) {
                const int lane = base + i;
                if (((act >> lane) & 1u) != 0u &&
                    lane_quarter(off[static_cast<size_t>(lane)]) == q) {
                    b.served |= 1u << lane;
                }
            }
            w.beat[static_cast<size_t>(w.n++)] = b;
        }
    }
    return w;
}

inline int phased_beats(const std::array<uint32_t, kLanes>& off, uint32_t mask,
                        int beat_lanes, bool banked, bool identity) {
    return phased_walk(off, mask, beat_lanes, banked, identity).n;
}

// Unpacks the flat `cmd_off_q` port convention — `kOffW` bits per lane, packed
// across a 32-bit word array — into one entry per lane.
inline std::array<uint32_t, kLanes> unpack_offsets(const uint32_t* words) {
    std::array<uint32_t, kLanes> off{};
    constexpr uint32_t kMask = (1u << kOffW) - 1u;
    for (int l = 0; l < kLanes; l++) {
        const int lo = l * kOffW;
        const int word = lo / 32;
        const int shift = lo % 32;
        uint32_t v = words[word] >> shift;
        if (shift + kOffW > 32) {
            v |= words[word + 1] << (32 - shift);
        }
        off[static_cast<size_t>(l)] = v & kMask;
    }
    return off;
}

// Applies one published writeback beat (`wbb_*`) to a mirrored gather row:
// decodes the phase one-hot and overwrites exactly the beat's SERVED slots,
// leaving every other slot alone — a slot no beat serves keeps a previous
// extraction's value, which the operation's mask tells the consumer to ignore.
// Returns the decoded phase, or -1 when the one-hot does not carry exactly one
// bit (the caller's check macro owns the reporting). `DataPort` is the
// Verilated `wbb_data_q` array of any DUT that publishes the face.
template <typename DataPort>
inline int apply_wb_beat(uint32_t ph_oh, uint32_t srv, const DataPort& data,
                         int beat_lanes, std::array<uint32_t, kLanes>& row) {
    const int beats = kLanes / beat_lanes;
    int phase = -1;
    int set_bits = 0;
    for (int p = 0; p < beats; p++) {
        if (((ph_oh >> p) & 1u) != 0u) {
            phase = p;
            set_bits++;
        }
    }
    if (set_bits != 1) {
        return -1;
    }
    for (int l = 0; l < beat_lanes; l++) {
        if (((srv >> l) & 1u) == 0u) {
            continue;
        }
        row[static_cast<size_t>(phase * beat_lanes + l)] =
            static_cast<uint32_t>(data[l]);
    }
    return phase;
}

}  // namespace l1walk

#endif  // RTL_TB_L1_COMMON_L1_PHASED_WALK_H_
