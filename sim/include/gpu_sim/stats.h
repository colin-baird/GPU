#pragma once

#include "gpu_sim/types.h"
#include <cstdint>
#include <iostream>
#include <array>
#include <string>

namespace gpu_sim {

struct Stats {
    // Global
    uint64_t total_cycles = 0;
    uint64_t total_instructions_issued = 0;
    // Set true iff a whole-SM panic drain hit MAX_DRAIN_CYCLES without the
    // pipeline going quiescent — the escape-hatch halt (spec §4.8.1 step 5,
    // §4.8.4 point 7). A stuck unit is otherwise indistinguishable from a
    // clean drain; the runner's panic diagnostic surfaces this bit. Stays
    // false on a normal drain-then-halt and on any non-panicking run.
    bool panic_drain_timeout = false;

    // Issue-time instruction mix. Every instruction that consumes the
    // scheduler's single issue slot is counted in exactly one bin of
    // issued_by_type, so sum(issued_by_type) == total_instructions_issued.
    // The three sub-histograms further split the bins whose opcode identity
    // matters for ISA work: ALU_R/ALU_I by AluOp (issued_alu_r_ops /
    // issued_alu_i_ops), LOAD/STORE by MemOp, MUL/DIV by MulDivOp. Each
    // sub-histogram's NONE slot stays zero for well-formed instructions.
    // Counted at issue, not at retire: a squashed wrong-path instruction is
    // never issued, and an issue-consumed op (BARRIER/TWAIT/CPWAIT/TMEMBASE)
    // counts even though it never reaches an execution unit.
    static constexpr size_t kNumInstructionTypes =
        static_cast<size_t>(InstructionType::INVALID) + 1;
    static constexpr size_t kNumAluOps = static_cast<size_t>(AluOp::NONE) + 1;
    static constexpr size_t kNumMemOps = static_cast<size_t>(MemOp::NONE) + 1;
    static constexpr size_t kNumMulDivOps =
        static_cast<size_t>(MulDivOp::NONE) + 1;
    std::array<uint64_t, kNumInstructionTypes> issued_by_type{};
    std::array<uint64_t, kNumAluOps> issued_alu_r_ops{};
    std::array<uint64_t, kNumAluOps> issued_alu_i_ops{};
    std::array<uint64_t, kNumMemOps> issued_mem_ops{};
    std::array<uint64_t, kNumMulDivOps> issued_muldiv_ops{};

    // Per-warp
    std::array<uint64_t, MAX_WARPS> warp_instructions{};
    std::array<uint64_t, MAX_WARPS> warp_cycles_active{};
    std::array<uint64_t, MAX_WARPS> warp_stall_scoreboard{};
    std::array<uint64_t, MAX_WARPS> warp_stall_buffer_empty{};
    std::array<uint64_t, MAX_WARPS> warp_stall_branch_shadow{};
    std::array<uint64_t, MAX_WARPS> warp_stall_unit_busy{};
    // Cycles a warp was parked at a BARRIER awaiting release. The spread across
    // warps is the arrival skew (early arrivers accumulate more parked cycles).
    std::array<uint64_t, MAX_WARPS> warp_stall_barrier{};
    // Cycles a warp was parked at a GBARRIER awaiting the machine-level release.
    // The peer of warp_stall_barrier on the grid-barrier plane; because the
    // release comes from outside the SM, the spread here also carries the wait
    // on the slowest SM in the grid.
    std::array<uint64_t, MAX_WARPS> warp_stall_gbarrier{};

    // Pipeline
    uint64_t fetch_skip_count = 0;
    uint64_t fetch_skip_backpressure = 0;   // fetch stalled: decode hasn't consumed previous output
    uint64_t fetch_skip_all_full = 0;        // fetch stalled: all warp instruction buffers at capacity
    // Words that left the fetch register without ever being enrolled
    // (spec sec 4.2): fetched during the two-cycle window of a registered
    // redirect or retirement (the resolve cycle and the apply cycle), and
    // fetched off the sequential guess behind a taken word (the prefetch
    // squash). Each is a fetch slot spent on a dead word.
    uint64_t fetch_doomed_words = 0;
    uint64_t fetch_squashed_words = 0;
    uint64_t scheduler_idle_cycles = 0;
    uint64_t scheduler_frontend_stall_cycles = 0;  // idle: ≥1 active warp has empty buffer
    uint64_t scheduler_stall_backend_cycles = 0;   // idle: all active warps have instructions but can't issue

    // Issue-scoreboard stall reasons. These give finer-grained breakdowns of
    // the warp_stall_unit_busy[] family above. Indexed by the seven real
    // ExecUnit values (ALU..TENSOR); the SYSTEM and TENSOR slots stay zero
    // (SYSTEM has no fixed unit; TENSOR reserves no writeback-bitmap slot and
    // has no unit-busy poll — its own backpressure is tensor_fifo_full_stall_cycles
    // below).
    //   - unit_busy: issue blocked because a non-pipelined unit (DIVIDE /
    //     SFU) is still occupied by an iterative op (unit_busy_[u] > 0).
    //   - writeback_contention: issue blocked because the predicted writeback
    //     cycle is already claimed in the writeback bitmap (the scheduler
    //     proactively avoided a fixed-vs-fixed writeback collision).
    //   - ldst_fifo_full: an LDST issue blocked by FIFO-occupancy accounting.
    std::array<uint64_t, NUM_REAL_EXEC_UNITS> scheduler_unit_busy_stall_cycles{};
    std::array<uint64_t, NUM_REAL_EXEC_UNITS> scheduler_writeback_contention_stall_cycles{};
    uint64_t scheduler_ldst_fifo_full_stall_cycles = 0;
    // Scheduler scans where a GLOBAL memory op was refused because its warp
    // already had gather_entries entries outstanding in the LSU (spec sec 4.3's
    // per-warp LSU-outstanding gate). The successor waits in its own
    // instruction buffer instead of at the shared addr-FIFO head, so it blocks
    // only its own warp. Surfaced as WAIT_LSU_OUTSTANDING.
    uint64_t scheduler_lsu_outstanding_stall_cycles = 0;
    // Cycles a TMMA/TMEMLD/TMEMZ issue was refused because the tensor
    // orchestrator's FIFO-occupancy accounting (§4.3, the LDST-gate clone)
    // predicted an overflow. Distinct from scheduler_unit_busy_stall_cycles
    // because TENSOR has no compile-time unit-busy poll.
    uint64_t tensor_fifo_full_stall_cycles = 0;
    // Cycles a warp was ineligible at TWAIT because its outstanding-tensor
    // counter was still above the wait threshold (v1: always 0).
    uint64_t twait_stall_cycles = 0;
    // Cycles a CPASYNC issue was refused because the copy engine's
    // FIFO-occupancy accounting (§4.3, WAIT_COPY_FIFO_FULL — the tensor-gate
    // clone) predicted an overflow. Distinct from
    // scheduler_unit_busy_stall_cycles because COPY has no unit-busy poll.
    uint64_t copy_fifo_full_stall_cycles = 0;
    // Cycles a warp was ineligible at CPWAIT because its outstanding-copy
    // counter was still above the wait threshold (§2.7.3).
    uint64_t cpwait_stall_cycles = 0;

    // Barrier synchronization (all-warp BARRIER). barrier_arrivals counts
    // BARRIER instructions issued (one per warp per barrier reached);
    // barrier_releases counts release broadcasts (one per barrier satisfied,
    // i.e. once every resident warp has arrived). For a single all-warp barrier,
    // arrivals == num_warps and releases == 1; a barrier in an N-iteration loop
    // produces releases == N.
    uint64_t barrier_arrivals = 0;
    uint64_t barrier_releases = 0;

    // Grid-barrier synchronization (cross-SM GBARRIER). gbarrier_arrivals counts
    // GBARRIER instructions issued on THIS SM (one per warp per grid barrier
    // reached); gbarrier_releases counts the releases this SM was granted. The
    // release is not self-granted: an SM becomes ready (every resident warp
    // arrived and the SM drained) and waits for the machine to release every
    // ready SM together, so for a grid barrier crossed once by every warp
    // arrivals == num_warps and releases == 1 on each SM.
    uint64_t gbarrier_arrivals = 0;
    uint64_t gbarrier_releases = 0;
    // Cycles this SM spent with every resident warp parked at a GBARRIER —
    // from the last arrival through the cycle before the release is
    // consumed, so the SM's own drain, the wait for the other SMs and the
    // sync node's release latency all land here. Counted by the lockstep
    // multi-SM driver, which ticks a parked SM through real machine cycles;
    // zero on a single-SM run, whose self-release is immediate.
    uint64_t gbarrier_parked_cycles = 0;
    // The subset of those cycles on which the SM was presenting ready to the
    // sync node (all-arrived AND drained): the cross-SM wait proper plus the
    // node's registered ranks.
    uint64_t gbarrier_ready_wait_cycles = 0;

    uint64_t operand_collector_busy_cycles = 0;
    uint64_t branch_predictions = 0;
    uint64_t branch_mispredictions = 0;
    uint64_t branch_flushes = 0;

    // Warp divergence (spec sec 2.6). All counted at the ALU's evaluate()
    // resolve point (sim/src/timing/alu_unit.cpp), the same site
    // branch_predictions/branch_mispredictions/branch_flushes use, EXCEPT
    // setrpc_issued (SETRPC never reaches that resolve code -- it carries
    // DivergenceOutcome::NONE -- so it is counted at scheduler issue instead,
    // sim/src/timing/warp_scheduler.cpp) and divergence_stack_peak (read from
    // the functional model's own running high-water mark, mirrored into Stats
    // every issue). divergent_branches counts DIVERGE_PUSH resolutions (a
    // conditional branch whose taken mask split the active set -- a subset of
    // branch_flushes). join_switches / join_merges / join_nops partition
    // every JOIN resolution by outcome (join_switches is also a subset of
    // branch_flushes; join_merges/join_nops flush nothing). join_merges
    // counts MERGE RESOLUTIONS -- one per JOIN instruction the ALU resolved
    // as JOIN_MERGE -- NOT raw stack entries drained: the functional model
    // may collapse several same-rpc stack entries into a single JOIN_MERGE
    // outcome in one JOIN execution (spec sec 2.6, "several same-A entries
    // ... can merge in one JOIN execution"), and the timing model resolves
    // that as ONE ALU event, so this counter answers "how many JOINs
    // merged," not "how many stack entries were popped." divergence_stack_peak
    // is the maximum number of LIVE entries observed in any single warp's
    // reconvergence stack at any point during the run -- one scalar
    // high-water mark across all warps, not summed or per-warp. All six read
    // 0 on a uniform (divergence-free) binary.
    uint64_t divergent_branches = 0;
    uint64_t join_switches = 0;
    uint64_t join_merges = 0;
    uint64_t join_nops = 0;
    uint64_t setrpc_issued = 0;
    uint64_t divergence_stack_peak = 0;

    // Per execution unit
    struct UnitStats {
        uint64_t busy_cycles = 0;
        uint64_t instructions = 0;
    };
    UnitStats alu_stats;
    UnitStats mul_stats;
    UnitStats div_stats;
    UnitStats ldst_stats;

    // SFU (spec sec 2.3): busy_cycles + total instructions (like UnitStats),
    // plus a per-function-ID breakdown. func_instructions[fid] counts SFU ops
    // dispatched with function ID fid; raw TLOOKUP (funct3=0) counts as
    // function 0. instructions == sum(func_instructions).
    struct SfuStats {
        uint64_t busy_cycles = 0;
        uint64_t instructions = 0;
        std::array<uint64_t, 16> func_instructions{};
    };
    SfuStats sfu_stats;

    // Memory system
    uint64_t cache_hits = 0;
    uint64_t cache_misses = 0;
    uint64_t load_hits = 0;
    uint64_t load_misses = 0;
    uint64_t store_hits = 0;
    uint64_t store_misses = 0;
    uint64_t mshr_stall_cycles = 0;
    uint64_t write_buffer_stall_cycles = 0;
    // Unique-128-byte-lines-per-memory-access histogram (leader-election
    // coalescing). Index N-1 counts accesses that touched exactly N unique
    // lines, for N in 1..32: index 0 = fully coalesced (1 line), index 31 =
    // fully scattered (32 lines). total_line_requests is the sum of unique
    // lines over all accesses — the number of cache line requests issued.
    // A divergent access (§2.6) counts only its ACTIVE lanes' lines; inactive
    // lanes' stale addresses never contribute a line request.
    std::array<uint64_t, WARP_SIZE> unique_lines_histogram{};
    uint64_t total_line_requests = 0;
    uint64_t external_memory_reads = 0;
    uint64_t external_memory_writes = 0;
    uint64_t external_read_latency_total = 0;   // sum of submit→response cycles for completed external reads
    uint64_t external_read_latency_count = 0;   // number of external reads contributing to the total
    uint64_t total_load_latency = 0;
    uint64_t total_loads_completed = 0;
    uint64_t gather_buffer_stall_cycles = 0;
    uint64_t gather_buffer_port_conflict_cycles = 0;
    // Idealized global load/store path (SimConfig::ideal_ldst_latency_cycles;
    // zero on any run using the real memory system). ideal_ldst_ops counts
    // warp memory ops the black box retired; ideal_ldst_latency_total sums
    // their achieved agen-entry-to-result latency, which is the configured
    // latency plus whatever the per-warp outstanding-load limit and the
    // single gather-buffer deposit port added. Their quotient is what the
    // sweep actually delivered, as opposed to what it requested.
    uint64_t ideal_ldst_ops = 0;
    uint64_t ideal_ldst_latency_total = 0;
    // Completed loads whose destination register is x0. The load executed in
    // full (claimed a gather buffer, accessed the cache/memory, and assembled
    // every active lane, §2.6), but writing x0 is a nop, so the completed
    // gather buffer is dropped without being presented to the writeback
    // arbiter — it occupies no writeback-port cycle. Counts one per such
    // dropped load.
    uint64_t loads_dropped_x0 = 0;
    uint64_t mshr_merged_loads = 0;
    uint64_t mshr_merged_stores = 0;
    // Accesses the tag answered HIT for that were nonetheless dispositioned as
    // secondaries, because a same-line chain still held an un-drained member
    // (spec sec 5.4 *Guaranteed*: residency is not the hit condition). They are
    // counted as hits above -- the tag's answer is what hit/miss means -- so
    // this is the population that pays a chain turn instead of a hit's
    // schedule, and it consumes one MSHR each. A subset of cache_hits.
    uint64_t resident_chained_accesses = 0;
    // Cycles a miss disposition's ALLOCATE was held because a write-through
    // record for the same line was still inside the cache, where sec 5.3.2's
    // read-ordering screen cannot see it (spec sec 5.4). The allocate is where
    // the external read is issued, so holding it is what keeps the read behind
    // the write. The complement of read_screen_hold_cycles, one stage earlier.
    uint64_t record_read_hold_cycles = 0;
    // Cycles a client command was refused because a chain-closing pin clear
    // for its own line was presented on that cycle. The tag array and the MSHR
    // file are registered, so a verdict taken on that one cycle reads a
    // departing tail and a pin already committed to drop; the producer
    // re-presents against the honest answer next cycle.
    uint64_t chain_close_retry_cycles = 0;
    uint64_t line_pin_stall_cycles = 0;
    uint64_t secondary_drain_cycles = 0;
    // Cycles a load or store command was rejected because a fill installed
    // into its set the same cycle (registered tag array fill-conflict retry).
    uint64_t fill_conflict_retry_cycles = 0;
    // Cycles a write-through enqueue was refused because the single
    // write-buffer enqueue port was already claimed this cycle.
    uint64_t write_buffer_port_conflict_cycles = 0;
    // Store misses served by write-around (spec §5.3): no MSHR, no external
    // read, no tag install -- the store's masked bytes went straight to the
    // write buffer. A subset of store_misses; the complement is the store
    // misses that found a same-line fill in flight and chained as secondaries.
    uint64_t write_around_store_misses = 0;
    // Cycles an external read submission was held by the write-buffer
    // read-ordering screen (spec §5.3.2): its line address matched a
    // still-queued write-through, so the write drains first. The cache half of
    // §5.4's store->load closure.
    uint64_t read_screen_hold_cycles = 0;
    // Cycles the external port held a read command because an earlier
    // overlapping write was still outstanding inside the backend (spec §5.6.1
    // same-address ordering). The port half of §5.4's store->load closure, and
    // the complement of read_screen_hold_cycles: the screen covers the window a
    // write sits in the write buffer, this covers the window past submission.
    uint64_t external_read_order_hold_cycles = 0;
    // The F2 HBM path (memory_backend "hbm_f2", the simulator's mirror of
    // spec §5.6.2). Per pseudo-channel, this SM's line reads, line writes
    // and the AXI beats they carried, keyed by the slice map's verdict;
    // the accesses whose pseudo-channel lies outside the port's crossbar
    // segment; the cycles a command stood refused at a bridge face
    // (`avl_waitrequest`), with the same-address read-after-write hold's
    // share of them; and the AXI ticks a non-local R beat or W beat of this
    // SM's ports stood ready but was held off its master pair's lateral
    // crossbar link (busy, or granted to the pair's other master).
    std::array<uint64_t, 32> hbm_pc_reads{};
    std::array<uint64_t, 32> hbm_pc_writes{};
    std::array<uint64_t, 32> hbm_pc_beats{};
    uint64_t hbm_nonlocal_accesses = 0;
    uint64_t hbm_bridge_stall_cycles = 0;
    uint64_t hbm_bridge_raw_hold_cycles = 0;
    uint64_t hbm_lateral_stall_ticks = 0;
    // Shared lane<->line network (spec §5.3.1 Port model). Beats spent
    // moving data across the lane/line boundary: one per beat, so an
    // operation contributes its own granted beat count -- the phased
    // quarter walk's N in [4, 16] under the architectural banked port, a
    // fixed 4 for every fill, and exactly WARP_SIZE / line_port_beat_lanes
    // under the unconditional anchor. At the degenerate one-beat
    // line_port_beat_lanes = 32 anchor the network is a single-cycle port
    // that the gather and scatter directions can each use in the same cycle,
    // so this counts operations rather than exclusive busy cycles; at
    // narrower widths it is the network's exclusive occupancy.
    uint64_t line_port_busy_cycles = 0;
    // Cycles a fill (load extraction or write-allocate compose) was deferred
    // because the lane<->line network was busy.
    uint64_t line_port_wait_fill_cycles = 0;
    // Cycles a secondary-chain drain was held because the lane<->line
    // network was busy.
    uint64_t line_port_wait_drain_cycles = 0;
    // Cycles a load-hit or store-hit command was refused SOLELY because the
    // lane<->line network was busy — distinct from the same-tick apply-port
    // losses counted by gather_buffer_port_conflict_cycles /
    // write_buffer_port_conflict_cycles.
    uint64_t line_port_wait_cmd_cycles = 0;
    // Dynamic-packing would-cost of the banked lane<->line datapath (4
    // quarter banks x 32 bytes, up to 8 lanes of arbitrary gather/scatter
    // against a single quarter per beat; l1_bank_group_beat_count in
    // coalescing_unit.h). This is the beat lower bound an ideal cross-phase
    // repacker could achieve, NOT the architectural charge -- that is the
    // fixed-phase pair below.
    // Recorded UNCONDITIONALLY once per ACCEPTED line request under BOTH
    // mappings, whatever SimConfig::l1_banked_line_port / l1_bank_packing
    // say -- the classifiers are pure, so every run reports every scheme's
    // cost and the knobs change only which one is charged.
    // Caveat: a primary load miss's extraction actually rides its fixed
    // 4-beat fill, so for primaries these record the datapath's would-cost
    // of the lane group, not a charge the banked model levies at fill time.
    uint64_t l1_bank_beats_quarter = 0;
    uint64_t l1_bank_beats_interleaved = 0;
    // Per-line-request raw-packing histograms, index packing-1; packing is
    // in [1, 7] (sum over 4 banks of ceil(lanes_in_bank / 8), 32 lanes max).
    // A dynamic-scheme charge floors at the unconditional 4 beats
    // (L1Cache::resolve_port_beats), so mass at or below index 3 is the
    // headroom only an early-exit sequencer could recover (not modeled) and
    // mass above index 3 is the fragmentation cost that scheme would add;
    // the architectural charge is the fixed-phase pair below. A dynamic
    // charge total is derivable as sum over i of max(4, i+1) * hist[i].
    std::array<uint64_t, 8> l1_bank_beats_histogram_quarter{};
    std::array<uint64_t, 8> l1_bank_beats_histogram_interleaved{};
    // Fixed-phase packing of the same requests (l1_fixed_phase_beat_count in
    // coalescing_unit.h) -- the ARCHITECTURAL walk (spec §5.3), so the
    // quarter-mapped total is the charge the default configuration levies:
    // the beat sequencer walks the four fixed lane phases (lanes 0-7, 8-15,
    // 16-23, 24-31) in ascending order and a phase whose active lanes span
    // multiple quarters serializes one beat per touched quarter in ascending
    // quarter order; empty / single-quarter phases cost their one beat (no
    // early exit). The same fill caveat as above applies. Recorded with
    // the same unconditional once-per-accepted-line-request discipline as
    // the counters above, under both mappings. Totals are the packing sums;
    // histograms are indexed beats - 4 (the fixed walk's floor, range
    // [4, 16] -> 13 bins), so index 0 counts requests the simple
    // first-8-lanes-first beat order serves with NO repacking and all other
    // mass is the serialization the missing repacking hardware would cost.
    uint64_t l1_fixed_phase_beats_quarter = 0;
    uint64_t l1_fixed_phase_beats_interleaved = 0;
    std::array<uint64_t, 13> l1_fixed_phase_histogram_quarter{};
    std::array<uint64_t, 13> l1_fixed_phase_histogram_interleaved{};

    // Shared memory (scratchpad).
    uint64_t shared_mem_loads = 0;
    uint64_t shared_mem_stores = 0;
    // Sum over warps of (bank_conflict_degree - 1), i.e. the EXTRA cycles
    // spent serializing bank conflicts beyond the 1-cycle conflict-free
    // baseline. A fully conflict-free / fully-broadcast access contributes 0;
    // an all-same-bank distinct-words access contributes 31. A divergent
    // access (§2.6) computes degree over only its ACTIVE lanes; inactive
    // lanes' stale addresses cannot inflate the conflict degree.
    uint64_t shared_mem_bank_conflicts = 0;
    // Bank-conflict-degree histogram. Index N-1 counts warp accesses whose
    // degree (= max distinct words per bank, broadcast-aware, over active
    // lanes only) was exactly N, for N in 1..WARP_SIZE. Index 0 = fully
    // coalesced/broadcast (degree 1), index 31 = worst-case 32-way conflict.
    // Mirrors the shape of unique_lines_histogram.
    std::array<uint64_t, WARP_SIZE> shared_mem_conflict_histogram{};
    // Lane->bank routing shape of a SHLD/SHST access -- the scratchpad
    // datapath capability a single-cycle service of the access would require.
    // Computed over ACTIVE lanes only by smem_access_pattern()
    // (shared_memory_unit.h), the peer of bank_conflict_degree(); indexes
    // shared_mem_pattern_loads / shared_mem_pattern_stores below. Ordered
    // from cheapest routing to most general.
    enum class SmemAccessPattern : uint8_t {
        IDENTITY = 0,   // one shared bank row, bank(l) == l -- fixed mapping
        XOR_PERM,       // one shared bank row, bank(l) == l ^ s, constant s
        BROADCAST,      // all active lanes access one single word
        SEG_BROADCAST,  // one shared bank row, degree 1, duplicate words
        ROW_PERM,       // one shared bank row, non-XOR lane<->bank permutation
        MULTI_ROW,      // degree 1 but banks addressed at differing rows
        CONFLICTED,     // bank_conflict_degree >= 2 (multicycle regardless)
        COUNT
    };
    static constexpr size_t kNumSmemPatterns =
        static_cast<size_t>(SmemAccessPattern::COUNT);
    // Access-pattern histograms, one entry per SmemAccessPattern, split by
    // direction because loads exercise the read-routing datapath and stores
    // the write-routing datapath.
    std::array<uint64_t, kNumSmemPatterns> shared_mem_pattern_loads{};
    std::array<uint64_t, kNumSmemPatterns> shared_mem_pattern_stores{};
    // SHST accesses that started draining (popped from shared_mem_fifo_)
    // while the tensor streamer held its SMEM read-port grant -- the direct
    // observability signal for the dual-port write-port overlap (spec sec
    // 5.7, shared_mem_dual_port). Always 0 in single-port mode, where the
    // grant blocks the whole pop path.
    uint64_t shared_mem_stores_during_stream = 0;
    // Fixed bank->slot datapath split, computed on every FIFO pop by
    // smem_fixed_mapping_fast_path() / smem_distinct_word_count()
    // (shared_memory_unit.h) irrespective of config.shared_mem_fixed_mapping:
    // the predicates are pure, so a run charging the bank-conflict degree
    // still reports what the fixed-mapping datapath would cost.
    // ..._fast_accesses counts accesses that datapath serves in
    // WARP_SIZE / banks bank cycles, one per lane phase (a butterfly-routable
    // lane->bank mapping; loads additionally per-phase row-uniform, stores
    // additionally all-XOR bijective or per-phase row-uniform);
    // ..._slow_accesses counts the rest, which it serves word-serially, and
    // ..._slow_cycles sums their distinct-word counts -- the bank-cycle total
    // the slow path costs.
    uint64_t shared_mem_fixed_fast_accesses = 0;
    uint64_t shared_mem_fixed_slow_accesses = 0;
    uint64_t shared_mem_fixed_slow_cycles = 0;

    // Tensor core (weight-stationary systolic array orchestrator, spec sec
    // 4.6.1). tensor_mma_count is the number of TMMA ops completed (each one
    // 16x16x16 = 4096 MACs). tensor_tile_cycles counts cycles in which any
    // weight/activation stream or TMEMLD/TMEMZ execute cycle is active (array
    // utilization). tensor_stream_smem_blocked_cycles counts cycles the
    // streamer holds its SMEM ownership grant -- the read ports under
    // dual-port banks (the SHLD starvation window; SHST drains concurrently
    // on the write ports), the whole port under single-port banks (the
    // SHLD/SHST starvation window). Spec sec 5.7.
    uint64_t tensor_mma_count = 0;
    uint64_t tensor_tile_cycles = 0;
    uint64_t tensor_stream_smem_blocked_cycles = 0;
    // Orchestrator-FIFO occupancy histogram (spec Appendix B.3: "tensor_fifo_
    // occupancy histogram"). Index N counts non-frozen cycles on which the
    // committed FIFO held exactly N queued TMEM-writing ops, for N in 0..16 --
    // a fixed 17-bucket array. Mirrors the shape of
    // shared_mem_conflict_histogram/unique_lines_histogram; unlike those two,
    // the bucket count is fixed rather than sized from WARP_SIZE, so any
    // occupancy above 16 clamps into the last bucket. NOTE: at the default
    // tensor_fifo_depth of 128 the clamp bucket is the common case in steady
    // state -- bucket 16 means "16 or more queued", not "full"; bucket 0
    // (empty = array starvation) remains the diagnostic bucket.
    // Sampled once per non-frozen cycle in TensorUnit::commit() (never on a
    // writeback-stall-frozen re-evaluation, which returns before reaching the
    // sample point).
    std::array<uint64_t, 17> tensor_fifo_occupancy_histogram{};

    // SMEM -> array operand staging buffer (spec sec 4.6.1).
    // tensor_stage_fills counts staging fills STARTED (one per TMMA; TMEMLD
    // bypasses the buffer and TMEMZ reads no SMEM, so neither contributes).
    // tensor_stage_fetch_cycles is the total 128-B bank-row fetch cycles
    // those fills consumed -- the streamer's true SMEM read-port footprint,
    // which under the buffer is the ownership window rather than the whole
    // tile period. Every fill fetches both tiles, so tensor_stage_fetch_cycles
    // is exactly 2 x compute_tile_fetches() per fill.
    // tensor_stage_start_stall_cycles counts cycles on which the next op was
    // otherwise eligible to start (pipeline ordering satisfied) but its
    // operands were not yet resident -- the start gate's cost. It is 0 in
    // steady state, where the fill of tile n+1 completes during tile n's
    // stream.
    uint64_t tensor_stage_fills = 0;
    uint64_t tensor_stage_fetch_cycles = 0;
    uint64_t tensor_stage_start_stall_cycles = 0;

    // SMEM streamer bank model (spec sec 4.6.1 operand contract C1-C3).
    // OBSERVATION ONLY: none of these feed back into timing -- a systolic
    // array streaming on a fixed cadence has no backpressure path, so a
    // streamer bank conflict cannot be absorbed as extra cycles the way a
    // SHLD/SHST conflict is. They exist to prove the operand layout software
    // stages is realizable on real banked BRAM.
    //
    // *_violations count OPS (one TMMA/TMEMLD each) that broke a clause:
    // align = C1 (operand base not tile-row aligned), interstream = C2 (the
    // weight and activation streams contend for a bank in the same cycle),
    // intrastream = C3 (one stream's own words in a cycle collide).
    // contract_violations counts ops breaking ANY clause, so it is <= the sum
    // of the three (one op can break several).
    uint64_t tensor_stream_align_violations = 0;
    uint64_t tensor_stream_interstream_violations = 0;
    uint64_t tensor_stream_intrastream_violations = 0;
    uint64_t tensor_stream_contract_violations = 0;
    // Summed (degree - 1) over every modelled stream cycle: the serialization
    // the banks WOULD impose if the streamer could stall. A magnitude for
    // ranking violations, not a cycle count that was actually charged.
    uint64_t tensor_stream_bank_conflict_cycles = 0;
    // Worst-per-op degree histogram, same shape/indexing as
    // shared_mem_conflict_histogram: index N-1 counts ops whose worst
    // modelled per-cycle degree was exactly N. Index 0 (degree 1) is the
    // conflict-free bucket and should be the ONLY populated bucket once the
    // operand layout conforms.
    std::array<uint64_t, WARP_SIZE> tensor_stream_conflict_histogram{};

    // Same-warp TMEMRD hazard checker (TmemHazardTracker). OBSERVATION ONLY,
    // like the streamer bank model above, and with no RTL analog at all: it
    // guards a failure the simulator is otherwise structurally blind to,
    // because the functional model executes at issue in program order and a
    // TMEMRD of a still-pending row returns the "right" value here while it
    // would return a torn/stale one on hardware.
    //   tmemrd_issued_nonzero_count  TMEMRDs that ISSUED while the issuing
    //     warp's outstanding-tensor counter was nonzero. Legal (hardware has
    //     no TMEMRD issue gate, spec sec 4.3) but only safe when the warp's
    //     TWAIT threshold provably retired the rows being read, so a nonzero
    //     value marks a kernel to audit against the wait-group discipline.
    //   tmemrd_hazard_violations     TMEMRDs whose resolved TMEM row was
    //     covered by one of the issuing warp's own enqueued-but-unretired
    //     TMMA/TMEMLD/TMEMZ writes -- a SOFTWARE-CONTRACT violation that would
    //     corrupt silently on RTL. Any nonzero value is a bug in the kernel,
    //     not a performance datum. SimConfig::tmemrd_hazard_fatal turns it
    //     into an immediate std::runtime_error.
    // Both counted at TMEMRD issue in WarpScheduler::evaluate() (the
    // documented Stats-in-evaluate exception: the scheduler early-returns on a
    // writeback-stall cycle, so its body never runs twice for one cycle).
    uint64_t tmemrd_issued_nonzero_count = 0;
    uint64_t tmemrd_hazard_violations = 0;

    // TMEMRD parity issue-gate (spec sec 4.3, 7.1). Unlike the two counters
    // above this one is NOT observation-only -- it counts a real issue
    // deferral. TMEM is banked into two row-parity slices and the TMMA
    // accumulate is a read-modify-write, so the drain owns one parity's read
    // port each cycle. A TMEMRD candidate whose EXECUTE cycle (issue + 2, two
    // REGISTERED edges) collides with a same-parity accumulate read is held
    // out of issue for that cycle; this counts those cycles, one per gated
    // ready candidate. Parity alternates cycle by cycle along a drain, so a
    // candidate re-evaluated on consecutive cycles clears immediately; the
    // general bound is the accumulate window, since round-robin selection and
    // the parity alternation can share a period and skip a candidate on every
    // one of its turns until the drain ends. The machine is issue-bound, so a
    // gated cycle usually costs nothing -- another warp issues instead -- and
    // reading this against total cycles is how that is confirmed.
    // Counted in WarpScheduler::evaluate() (the same documented
    // Stats-in-evaluate exception as the two counters above).
    uint64_t tmemrd_parity_gate_cycles = 0;

    // Peak per-warp outstanding-tensor counter observed over the run: the
    // maximum of Scoreboard::current_outstanding_tensor(w) across every warp
    // and every non-frozen cycle. OBSERVATION ONLY, like the two checkers
    // above -- nothing reads it back.
    //
    // Why it exists: the counter is a uint8 (spec sec 8), and a kernel that
    // CONCENTRATES a whole SM tile's tensor stream on one warp (the
    // warp-specialized matmul_shared shape) puts hundreds of TMMA/TMEMZ ops on
    // a single counter. Overflow is structurally impossible -- the scheduler's
    // tensor-FIFO occupancy gate (spec sec 4.3) caps total in-flight ops at
    // tensor_fifo_depth, which SimConfig::validate() bounds at 255, and the
    // FIFO pops only at completion so its occupancy IS the in-flight count --
    // but "impossible by a gate elsewhere" is exactly the kind of coupling
    // worth measuring rather than asserting. A value at or near
    // tensor_fifo_depth means the issuing warp is riding the occupancy gate;
    // a value approaching 255 would mean the gate's bound has been broken.
    uint64_t tensor_outstanding_peak = 0;

    // Asynchronous global->SMEM copy engine (spec sec 2.7, 4.6.2, 5.7;
    // Appendix B.3). All informational -- none is a frozen architectural
    // metric, and every one is 0 for a binary that issues no CPASYNC.
    //   copy_descriptors_completed  descriptors whose LAST scratchpad write
    //                               committed (the CPWAIT release event).
    //   copy_rows_written           descriptor rows fully written to the
    //                               scratchpad under the write-port grant.
    //   copy_line_reads             covering global line reads the row walker
    //                               issued onto the shared transport.
    //   copy_engine_busy_cycles     cycles the command FIFO held work.
    //   copy_mem_wait_cycles        busy cycles on which no row was written
    //                               while a line read was UNRETURNED (counted
    //                               off the row window, not off buffer
    //                               residency, which outlives the read) -- the
    //                               memory-latency exposure the line-buffer
    //                               budget exists to hide. It also absorbs the
    //                               write path's own idle cycles, the row
    //                               formatter's re-prime among them, whenever
    //                               a LATER row still has a read outstanding:
    //                               the two are indistinguishable from this
    //                               counter alone, so read it beside
    //                               copy_rows_written rather than as a pure
    //                               memory-stall measure.
    //   copy_write_port_blocked_shst_cycles  cycles a SHST at the shared-mem
    //                               FIFO head was withheld because the engine
    //                               owned (or was acquiring) the write ports
    //                               -- the priority-inversion watch counter
    //                               (spec sec 5.7). Counted by the
    //                               SharedMemoryUnit, not the engine.
    uint64_t copy_descriptors_completed = 0;
    uint64_t copy_rows_written = 0;
    uint64_t copy_line_reads = 0;
    uint64_t copy_engine_busy_cycles = 0;
    // Copy-engine line-buffer occupancy histogram. Index N counts cycles on
    // which exactly N of the engine's line buffers were RESIDENT -- claimed
    // when their read issued, released only when the row they cover was
    // written (spec sec 4.6.2) -- so it is buffer occupancy rather than an
    // outstanding-read count, and index 0 counts every cycle the engine held
    // no line at all. Sized for the largest budget worth sweeping -- an
    // occupancy at or above kCopyInflightHistBins - 1 saturates into the last
    // bin. This is the burstiness instrument: aggregate
    // bandwidth cannot distinguish an engine that sustains a moderate rate
    // from one that alternates between saturated and idle, and the two want
    // opposite fixes.
    static constexpr size_t kCopyInflightHistBins = 33;
    std::array<uint64_t, kCopyInflightHistBins> copy_inflight_histogram{};
    uint64_t copy_mem_wait_cycles = 0;
    uint64_t copy_write_port_blocked_shst_cycles = 0;

    // Writeback. fixed_writeback_preempted_cycles counts cycles a DUE
    // reserved-slot writeback was held off because a higher-priority load took
    // the port. The due writeback is either a fixed-latency unit (ALU/MUL/
    // SFU) or a divide whose reserved slot is this cycle (a due divide
    // counts as a reserved fixed writeback now). This is the ONLY remaining
    // writeback-stall source — a divide finishing alongside a fixed retire
    // does not preempt; it waits in its completion slot instead.
    uint64_t fixed_writeback_preempted_cycles = 0;
    // Cycles the freeze domain actually held, i.e. cycles on which the
    // arbiter's REGISTERED writeback stall was high. One frozen cycle per
    // preempt event, one cycle later (spec sec 4.7), so on a completed run
    // this equals fixed_writeback_preempted_cycles by construction; the two
    // are counted separately because they name different cycles, and the
    // issue-boundary trace's WB_STALL record marks this one.
    uint64_t writeback_frozen_cycles = 0;
    // The subset of fixed_writeback_preempted_cycles whose preemptor was the
    // SharedMemoryUnit's SHLD completion rather than the global gather
    // buffer (sec 4.7, 5.7): every reserved load that arrives early or late
    // against its slot, and every unreserved one, preempts like any
    // LDST-typed source. The freeze it costs is the same one-cycle
    // writeback_frozen_cycles entry.
    uint64_t smem_writeback_preempt_cycles = 0;
    // SHLD reserved-writeback path (sec 4.3/4.7). reserved: fast-path shared
    // loads that claimed a writeback-bitmap slot at issue. hits: reserved
    // loads whose completion presented in exactly the reserved slot. early:
    // reserved loads that presented BEFORE their slot -- a writeback-stall
    // freeze elapsed while the freeze-exempt scratchpad kept draining, so the
    // result landed in a slot the bitmap never protected. late: reserved
    // loads that missed the slot (bank conflict, streamer ownership, queue
    // delay) and left it unused. reserve_deferral_cycles: scheduler scans in
    // which a reservable SHLD was deferred because its slot was already
    // claimed -- the 1-cycle issue-side cost that replaces a global freeze.
    uint64_t smem_wb_reserved = 0;
    uint64_t smem_wb_reserved_hits = 0;
    uint64_t smem_wb_reserved_early = 0;
    uint64_t smem_wb_reserved_late = 0;
    uint64_t smem_wb_reserve_deferral_cycles = 0;
    // Scheduler scans in which a TMMA/TMEMLD was refused by the sec 5.7
    // shared-store RAW gate: a shared op this stage issued has not completed
    // at the SharedMemoryUnit, or the unit's store path is not quiescent, so
    // the candidate's own staging SHSTs may not have reached the banks yet.
    uint64_t smem_store_drain_stall_cycles = 0;
    // Cycles on which every resident warp had arrived at the BARRIER but the
    // release was withheld because the scratchpad's store path was not yet
    // quiescent (sec 4.9, 5.7): an arrived warp's SHST was still queued,
    // draining, or landing on the banks.
    uint64_t barrier_smem_drain_hold_cycles = 0;
    // Divides that drained from the completion slot into an otherwise-idle
    // writeback cycle BEFORE their reserved slot (the early-exit latency win).
    uint64_t divide_opportunistic_drain_count = 0;
    // Divides that drained at their reserved writeback slot (the fallback when
    // the port was busy through the whole opportunistic window).
    uint64_t divide_reserved_drain_count = 0;

    void report(std::ostream& out, uint32_t num_warps) const;
    void report_json(std::ostream& out, uint32_t num_warps) const;
};

} // namespace gpu_sim
