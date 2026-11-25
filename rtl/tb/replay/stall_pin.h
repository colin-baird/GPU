// stall_pin — driving spec §4.7's registered writeback-stall freeze into a
// Verilated unit, whether that unit takes it as one wire or as a replica
// vector.
//
// THE CONTRACT IS UNCHANGED BY THE WIDTH. The freeze is one registered level:
// high means "this cycle's edge is frozen". A unit whose freeze fans out to
// more consumers than a single wire can reach at the SM's clock takes N copies
// of that same level instead, one per high-fanout consumer, identical on every
// cycle. The level semantics of every bit are the single-wire semantics.
//
// WHY A HARNESS MUST DRIVE EVERY BIT. Driving bit 0 alone leaves the remaining
// replicas tied low, so the consumers behind them advance through a cycle the
// rest of the unit froze. That half-freeze is not a loud failure -- it is a
// unit that computes plausible wrong answers -- so the count lives in exactly
// one declaration per unit (a StallReplicas specialization beside the unit's
// Verilated header) rather than at each drive site.
#pragma once

#include "gpu_sim/types.h"

#include <cstdint>

namespace rtl_replay {

// The tensor units' replica counts, mirroring the RTL's own: tensor_array
// takes one copy per dot-product unit, and both cluster nodes take
// TC_STALL_REPL, whose elaboration guard in tensor_core_cluster.sv pins it to
// DIM + 5 + TS_STALL_REPL -- the array's replicas, one for tensor_cmd_fe,
// tensor_stage's own slice, one each for tensor_seq and tensor_drain, and two
// for tensor_mem's accumulate and move/read halves (the cluster's FREEZE map
// holds the assignment). Declaring fewer than the RTL has leaves the surplus
// replicas tied low, and the unit then advances the consumers behind them
// through a frozen cycle -- which the freeze/hold checks in every tensor suite
// fail on.
constexpr int kTensorArrayStallReplicas =
    static_cast<int>(gpu_sim::TENSOR_ARRAY_DIM);
// tensor_stage splits along its staging buffer: one replica per tile store --
// weight and activation, per pair slot -- plus one for its control state. The
// count therefore follows SLOTS, so it is a function rather than a constant:
// a suite that builds several slot counts as separate Verilated classes names
// each one's width at its own specialization.
constexpr int tensor_stage_stall_replicas(int slots) { return 2 * slots + 1; }
// tensor_pkg::TENSOR_STAGE_PAIR_SLOTS, the shipped pair-slot count.
constexpr int kTensorStagePairSlots = 2;
constexpr int kTensorStageStallReplicas =
    tensor_stage_stall_replicas(kTensorStagePairSlots);
constexpr int kTensorClusterStallReplicas =
    kTensorArrayStallReplicas + 5 + kTensorStageStallReplicas;
// tensor_mem splits its own state into an accumulate half and a move/read
// half and takes one replica for each (its header names which gates which).
constexpr int kTensorMemStallReplicas = 2;

// Replica count of a unit's `stall` pin. The default is the single-wire form
// every fixed-latency unit carries; a unit that replicates specializes this.
template <typename Dut>
struct StallReplicas {
    static constexpr int kBits = 1;
};

// The Verilated storage class of a port pins its width to a range: CData holds
// 1..8 bits, SData 9..16, IData 17..32. A declared replica count outside its
// pin's range is drift between this header and the RTL, and writing bits above
// a pin's real width is undefined for Verilator -- so both bounds are checked
// where the count is used rather than trusted.
constexpr int stall_pin_min_bits(int pin_bytes) {
    return pin_bytes <= 1 ? 1 : 8 * (pin_bytes / 2) + 1;
}

// Drive the freeze level onto every replica of `dut`'s stall pin.
template <typename Dut>
inline void drive_stall(Dut& dut, bool level) {
    constexpr int kBits = StallReplicas<Dut>::kBits;
    constexpr int kPinBytes = static_cast<int>(sizeof(Dut::stall));
    static_assert(kBits >= 1 && kBits <= 32,
                  "a stall replica vector must fit one 32-bit word");
    static_assert(kBits <= 8 * kPinBytes &&
                      kBits >= stall_pin_min_bits(kPinBytes),
                  "StallReplicas<Dut> disagrees with the width of the pin "
                  "Verilator generated: re-read the RTL's stall port");
    const uint32_t all =
        kBits == 32 ? 0xFFFFFFFFu : ((UINT32_C(1) << kBits) - 1u);
    dut.stall = level ? all : 0u;
}

// True when the pin holds a legal freeze vector -- every replica low, or every
// replica high. A harness that half-drove the vector reads back false.
template <typename Dut>
inline bool stall_uniform(const Dut& dut) {
    constexpr int kBits = StallReplicas<Dut>::kBits;
    const uint32_t all =
        kBits == 32 ? 0xFFFFFFFFu : ((UINT32_C(1) << kBits) - 1u);
    const uint32_t held = static_cast<uint32_t>(dut.stall) & all;
    return held == 0u || held == all;
}

} // namespace rtl_replay
