#pragma once

#include "gpu_sim/types.h"
#include "gpu_sim/timing/execution_unit.h"
#include "gpu_sim/timing/reg.h"
#include "gpu_sim/timing/scoreboard.h"
#include "gpu_sim/stats.h"
#include <array>
#include <cstdint>
#include <optional>
#include <vector>

namespace gpu_sim {

// Gather-file writeback pipeline depth (spec §5.2.1): with T the first cycle a
// buffer's completion is visible, its request stands at T+3 (the round-robin pick,
// the value RAM's read issue, the RAM's output register). The x0 drop pays none.
constexpr uint32_t LSU_GATHER_WB_REQUEST_CYCLES = 3;

// Gather buffers per resident warp (spec §5.2.1); SimConfig::gather_entries'
// default.
constexpr uint32_t kDefaultGatherEntries = 4;

// One load gather buffer, the (warp, entry) pair of §5.2.1: the per-lane values of
// one in-flight load, written back once every lane of its expected mask is filled.
struct LoadGatherBuffer {
    bool busy = false;
    uint8_t dest_reg = 0;
    std::array<uint32_t, WARP_SIZE> values{};
    std::array<bool, WARP_SIZE> slot_valid{};
    uint32_t filled_count = 0;
    uint32_t pc = 0;
    uint64_t issue_cycle = 0;
    uint32_t raw_instruction = 0;
    // The load's active mask (§2.6), latched at the claim. Completion is
    // filled_count == popcount(expected_mask): inactive lanes are never filled.
    uint32_t expected_mask = 0xFFFFFFFFu;
    // Registered completion: readable from the cycle after the completing fill
    // lands, cleared by the release or the x0 drop.
    bool complete = false;
};

// The writeback request between the round-robin pick and the arbiter's accept;
// at most one is in flight (one RAM read port, one writeback face). It stands when
// `cycles_left` reaches zero, LSU_GATHER_WB_REQUEST_CYCLES after the pick.
struct GatherWritebackRequest {
    bool valid = false;
    // The flat (warp, entry) row picked; the round-robin runs over the whole file
    // (§5.2.1).
    uint32_t row = 0;
    uint32_t cycles_left = 0;
};

// REGISTERED claim request: staged by claim(), applied by the next cycle's
// evaluate().
struct GatherClaimRequest {
    bool valid = false;
    uint32_t warp_id = 0;
    // The lowest free entry of the warp's set, chosen by the coalescing unit and
    // carried on every line-request tag of the load (§5.2.1).
    uint32_t entry = 0;
    uint8_t dest_reg = 0;
    uint32_t pc = 0;
    uint64_t issue_cycle = 0;
    uint32_t raw_instruction = 0;
    // Becomes LoadGatherBuffer::expected_mask.
    uint32_t active_mask = 0xFFFFFFFFu;
};

// A buffer release, driven by consume_result() and applied by the same tick's
// commit() (LoadGatherBufferFile::next_release_).
struct GatherReleaseRequest {
    bool valid = false;
    // The flat buffer row, as in GatherWritebackRequest.
    uint32_t row = 0;
};

// The `num_warps x entries_per_warp` gather buffers of §5.2.1, an ExecutionUnit
// writeback source. A buffer is named by its (warp, entry) pair alone; fills of one
// load land before its writeback, and a warp's entries are unordered (§8's WAW gate
// keeps their destinations distinct). Fills and claims land in the staged buffers
// and consume_result() reads committed ones, so the cache -> gather -> writeback
// edge is REGISTERED and a claim's busy level is visible the next cycle. The two
// Wires (next_port_claimed_, next_release_) span a whole tick and are reset in
// commit(), not evaluate(). Not frozen by the writeback stall: seed_next() runs
// every cycle. The scoreboard pointer is null in unit fixtures.
class LoadGatherBufferFile : public ExecutionUnit, public RegisteredStage {
public:
    enum class GatherWriteSource : uint8_t { HIT, FILL };

    LoadGatherBufferFile(uint32_t num_warps, Stats& stats,
                         uint32_t entries_per_warp = kDefaultGatherEntries);

    // The per-warp outstanding-LSU counter (§4.3) a load decrements when its entry
    // ends (writeback release or x0 drop).
    void set_scoreboard(Scoreboard* scoreboard) { scoreboard_ = scoreboard; }

    // REGISTERED: true when the warp's whole entry set is busy (§5.2.1); a claim
    // shows here the cycle after it is applied.
    bool current_busy(uint32_t warp_id) const;
    // The lowest free entry of the warp's set, or nullopt; read by the coalescing
    // unit where it chooses the entry (§5.2, §5.2.1).
    std::optional<uint32_t> current_free_entry(uint32_t warp_id) const;
    // Flat row <-> (warp, entry) geometry.
    uint32_t row_of(uint32_t warp_id, uint32_t entry) const {  // timing-naming-allow: config only
        return warp_id * entries_per_warp_ + entry;
    }
    uint32_t warp_of(uint32_t row) const {  // timing-naming-allow: config only
        return row / entries_per_warp_;
    }
    uint32_t entries_per_warp() const { return entries_per_warp_; }  // timing-naming-allow: config

    // Stage a claim (at most one per cycle, asserted); evaluate() applies it next
    // cycle. `active_mask` (§2.6) becomes the buffer's expected_mask.
    void claim(uint32_t warp_id, uint32_t entry, uint8_t dest_reg, uint32_t pc,
               uint64_t issue_cycle, uint32_t raw_instruction,
               uint32_t active_mask = 0xFFFFFFFFu);

    // Write `lane_mask`'s lanes of `values` into the (warp, entry) buffer, visible
    // after the next commit(). Returns false if the extraction port was already
    // used this cycle, which next_port_claimed_ treats as an invariant breach.
    bool try_write(uint32_t warp_id, uint32_t entry, uint32_t lane_mask,
                   const std::array<uint32_t, WARP_SIZE>& values,
                   GatherWriteSource source);

    // ExecutionUnit interface. evaluate() runs before the cache's, so a write this
    // cycle sees the claim it applies.
    void seed_next() override;
    void evaluate() override;
    void commit() override;
    void reset() override;

    // Panic flush; same as reset().
    void flush();
    // REGISTERED: a writeback request stands (backs has_result_).
    bool current_has_result() const override { return has_result_.current(); }
    // Reads the standing request's committed buffer and drives its release.
    WritebackEntry consume_result() override;
    ExecUnit get_type() const override { return ExecUnit::LDST; }
    // A writeback source, never a dispatch target (LDST dispatches to LdStUnit).
    bool current_busy() const override { return false; }

    // True while any buffer is claimed or a writeback request is in flight; the
    // drain check needs the request term while cache and coalescer read idle.
    bool current_file_busy() const;

    uint32_t num_buffers() const { return num_warps_ * entries_per_warp_; }
    // Committed state of one buffer.
    const LoadGatherBuffer& buffer(uint32_t warp_id, uint32_t entry = 0) const {
        return buffers_.current()[row_of(warp_id, entry)];
    }
    // The same read by flat row, for the sweeps that walk the whole file.
    const LoadGatherBuffer& buffer_at_row(uint32_t row) const {  // timing-naming-allow: as buffer()
        return buffers_.current()[row];
    }

private:
    // Decrement §4.3's outstanding-LSU counter for the warp owning `row`.
    void release_outstanding(uint32_t row);

    uint32_t num_warps_;  // config
    // Buffers per warp (SimConfig::gather_entries).
    uint32_t entries_per_warp_;  // config
    Stats& stats_;        // config (back-pointer)
    Scoreboard* scoreboard_ = nullptr;  // back-pointer
    // REGISTERED buffers, indexed by row_of(); the whole vector is one register.
    Reg<std::vector<LoadGatherBuffer>> buffers_;
    // REGISTERED round-robin pick pointer; advances past each released row.
    Reg<uint32_t> rr_pointer_;
    // Guard on the one line-to-gather extraction per cycle (§5.3 *Port model*).
    // The only caller, L1Cache::apply_line_port_results, lands at most one GATHER
    // per cycle, so a second write in a cycle is an invariant breach.
    Wire<bool> next_port_claimed_;

    // REGISTERED claim request; a PulseReg, so a cycle with no claim latches none.
    PulseReg<GatherClaimRequest> claim_request_;

    // The release consume_result() drove this tick; at most one buffer retires per
    // cycle (one writeback port).
    Wire<GatherReleaseRequest> next_release_;

    // REGISTERED: the in-flight request's countdown has reached zero.
    Reg<bool> has_result_;

    // REGISTERED in-flight writeback request: picked round-robin from rr_pointer_
    // over completed non-x0 buffers, cleared when the arbiter accepts.
    Reg<GatherWritebackRequest> wb_request_;
};

} // namespace gpu_sim
