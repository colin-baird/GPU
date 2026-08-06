// replay_support — the pieces every workload trace replay shares: the
// logical/real time base, the seeded operand generator that stands in for the
// data the capture deliberately omits, tile reconstruction through the spec
// section 2.2 row swizzle, first-divergence reporting, and the common command
// line.
//
// The division of labour is the capture's: TIMING COMES FROM THE TRACE, VALUES
// COME FROM THE ORACLE. The timing model moves no operand bytes, so a replay
// invents them -- deterministically, as a function of the SMEM byte address
// alone, so that the bytes a DUT is driven with and the bytes an oracle is fed
// agree by construction rather than by a side channel.
#pragma once

#include "boundary_trace.h"

#include "gpu_sim/types.h"

#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace rtl_replay {

using Tile8 = std::array<std::array<int8_t, gpu_sim::TENSOR_ARRAY_DIM>,
                         gpu_sim::TENSOR_ARRAY_DIM>;
using Tile32 = std::array<std::array<int32_t, gpu_sim::TENSOR_ARRAY_DIM>,
                          gpu_sim::TENSOR_ARRAY_DIM>;

// ---------------------------------------------------------------------------
// Time base
//
// The comparator advances in REAL cycles, because that is the clock the DUT
// runs on and the only clock on which a freeze is observable. The capture
// timestamps every stream but STALL in TensorUnit LOGICAL cycles.
//
// The map is built by walking real time forward from the anchor: a real cycle
// named by a STALL record is FROZEN (the unit's `stall` pin is asserted, no
// logical cycle is spent, and no logical record may land on it), and every
// other real cycle advances logical time by exactly one. That construction is
// the same statement as `real(L) = anchor_real + (L - anchor_logical) +
// stalls_before(L)`, but it cannot disagree with itself about which cycles the
// "stalls before" set contains.
class ReplayTimeBase {
public:
    ReplayTimeBase(uint64_t anchor_real, uint64_t anchor_logical,
                   const std::vector<uint64_t>& stalls);

    uint64_t anchor_logical() const { return anchor_logical_; }
    uint64_t anchor_real() const { return anchor_real_; }

    // Real cycle a logical cycle at or after the anchor executes on. Throws
    // std::out_of_range for a logical cycle before the anchor.
    uint64_t real_of(uint64_t logical) const;

    // True if this real cycle is one the capture recorded as frozen.
    bool frozen(uint64_t real) const;

    // Real cycle one past the last one the given logical cycle needs, i.e. the
    // exclusive end of a replay that must reach `last_logical`.
    uint64_t real_end_for(uint64_t last_logical) const {
        return real_of(last_logical) + 1;
    }

private:
    // Extends the cached logical->real map to cover `logical`.
    void extend_to(uint64_t logical) const;

    uint64_t anchor_real_;
    uint64_t anchor_logical_;
    std::vector<uint64_t> stalls_; // sorted, strictly increasing
    mutable std::vector<uint64_t> real_of_logical_; // index = logical - anchor
    mutable size_t next_stall_ = 0;
};

// ---------------------------------------------------------------------------
// Seeded operand generator
//
// byte(addr) = f(seed, addr): a fixed cheap deterministic hash of the SMEM
// BYTE ADDRESS. Address-keyed rather than sequence-keyed is the load-bearing
// property -- two consumers reading the same address (the DUT stimulus and the
// oracle input, or two TMMAs fetching the same A base) get the same byte with
// no coordination.
uint8_t generated_byte(uint32_t seed, uint32_t address);

// The logical 16x16 INT8 tile whose bytes live at `base` under the spec
// section 2.2 intra-tile XOR row swizzle. The row un-permutation is applied
// here -- at staging-buffer READ-OUT, exactly where spec section 4.6.1 puts it
// -- through the sim's own `isa::tensor_tile_row_addr()`, which is the single
// authority for the permutation.
Tile8 generated_tile(uint32_t seed, uint32_t base);

// The 32 words a TMEMLD burst reads from `base`. TMEMLD's burst is linear:
// the section 2.2 swizzle applies to TMMA operand tiles only.
std::array<uint32_t, gpu_sim::TMEM_BANKS> generated_tmemld_row(uint32_t seed,
                                                               uint32_t base);

// ---------------------------------------------------------------------------
// tensor_array output-row unpacking
//
// The array's in-grid datapath is TENSOR_ARRAY_PSUM_W = 2*TENSOR_ACT_W +
// $clog2(TENSOR_ARRAY_DIM) = 20 signed bits (tensor_pkg.sv), so
// `out_row_data_q` packs TENSOR_ARRAY_DIM lanes of 20 bits, NOT one INT32 word
// per lane. tensor_core_cluster.sv sign-extends each lane to INT32 as pure
// wiring at the array -> tensor_mem edge; a harness watching the array in
// isolation must reproduce that to see the INT32 value the oracle computes.
// The narrowing is bit-exact by construction (a raw tile dot product is bounded
// by DIM * 16384 = 2^18), so this is a shape adaptation, never a value change.
constexpr int TENSOR_ARRAY_PSUM_W = 20;

// The whole packed row, lane by lane, from the Verilated wide port's words.
std::array<int32_t, gpu_sim::TENSOR_ARRAY_DIM>
unpack_array_out_row(const uint32_t* words);

// ---------------------------------------------------------------------------
// First-divergence reporting
//
// One machine-greppable line on stdout, then stop. Reporting every divergence
// would bury the first one, and after the first the DUT and the model are
// running different experiments anyway.
struct Divergence {
    uint64_t real_cycle = 0;
    uint64_t logical_cycle = 0;
    std::string signal;
    std::string expected;
    std::string got;
};

// Prints the divergence line. Returns a process exit status (nonzero) so a
// caller can `return report_divergence(...)`.
int report_divergence(const Divergence& divergence);

// ---------------------------------------------------------------------------
// Deliberate perturbations (the mutation gate)
//
// A replay that passes proves nothing until a broken input is shown to fail
// it. Each mutation corrupts exactly one thing on the DRIVE side -- never the
// expectations -- so a correct DUT must report a divergence.
enum class Mutation {
    NONE,
    // Flip one bit of one driven operand byte: a value error with correct
    // timing.
    OPERAND_BIT,
    // Delay the first tile's driven beat schedule by one cycle: a timing error
    // with correct values.
    BEAT_SHIFT,
    // Swap the line addresses of two consecutive driven WRITES, leaving their
    // cycles alone: an ordering error on the write path with correct values and
    // correct timing, which only the ack-to-issue-order pairing can catch.
    // Only the MEMORY replay (replay_lsu_mem_if) has a write channel to
    // perturb, and only its fixtures register this arm; it exits 2 rather than
    // running when the capture has no two writes to swap, so an arm that could
    // not be applied fails the gate instead of passing vacuously.
    WRITE_SWAP
};

struct ReplayOptions {
    std::string trace_path;
    uint32_t seed = 0x5EED1234u;
    // Replay at most this many of the trace's ops (0 = all). Applied
    // symmetrically to stimulus and expectations, so a truncated run is a
    // shorter replay rather than a different one.
    uint64_t max_records = 0;
    Mutation mutation = Mutation::NONE;
};

// Parses the shared command line. Throws std::invalid_argument on a bad or
// unknown argument; prints usage and exits 0 on --help.
ReplayOptions parse_replay_options(int argc, char** argv,
                                   const char* program_description);

} // namespace rtl_replay
