#pragma once

#include "gpu_sim/types.h"
#include <cstdint>
#include <string>
#include <stdexcept>
#include <vector>

// Size of the instruction BRAM in bytes. Overridable at build time via
// -DGPU_INSTR_MEM_BYTES so the simulator and the kernel_cc linker script
// (kernel_cc/runtime/gpu_kernel.ld.in) stay in lockstep — both are fed from the
// GPU_INSTR_MEM_BYTES CMake cache variable. See resources/kernel_cc_programming_model.md.
#ifndef GPU_INSTR_MEM_BYTES
#define GPU_INSTR_MEM_BYTES 32768
#endif

// The compiled-in default for SimConfig::hbm_config_path (the tree's own
// HBM2 pseudo-channel ini); the build sets it to the source path.
#ifndef GPU_SIM_HBM_F2_INI_PATH
#define GPU_SIM_HBM_F2_INI_PATH ""
#endif

namespace gpu_sim {

// Environment seed for SimConfig::shared_mem_fixed_mapping: true (the
// architectural default, spec sec 5.7) unless GPU_SIM_SMEM_FIXED_MAPPING is
// set to "0" -- the legacy bank-parallel conflict-degree charge, retained for
// A/B comparison. Read from the field's default initializer, so every
// SimConfig built anywhere in the tree -- including the ones the
// self-contained multi-launch benches construct themselves -- picks the
// override up with no per-bench wiring.
bool smem_fixed_mapping_env_default();

// Environment seed for SimConfig::shared_mem_banks: the spec sec 5.7 default
// (16) unless GPU_SIM_SHARED_MEM_BANKS names another power of two in
// [1, WARP_SIZE]. Same default-initializer mechanism as the flag above. The
// RTL replay capture fixtures pin 32 to match the shipped 32-bank RTL
// scratchpad until the RTL narrowing lands.
uint32_t smem_banks_env_default();

// Environment seed for SimConfig::write_buffer_depth: the spec sec 5.3.2
// default (4) unless GPU_SIM_WRITE_BUFFER_DEPTH names another value in
// [1, 256]. Same default-initializer mechanism as the flags above, so the
// store-queue depth can be swept across every bench -- including the
// self-contained multi-launch ones -- with no per-bench wiring. The bound
// validate() ties to this depth (dramsim3_request_fifo_depth, whose write
// region is exactly write_buffer_depth lines) is derived from it in the
// struct below, so a swept depth stays self-consistent.
uint32_t write_buffer_depth_env_default();

// Environment seed for SimConfig::l1_banked_line_port: true (the
// architectural default -- the banked quarter-bank lane<->line port, spec
// sec 5.3.1) unless GPU_SIM_L1_BANKED_LINE_PORT is set to "0", which selects
// the unconditional whole-line port kept as the regression anchor and A/B
// baseline. Same default-initializer mechanism as the flags above, so the
// anchor can be swept across every bench -- including the self-contained
// multi-launch ones -- with no per-bench wiring.
bool l1_banked_line_port_env_default();

// Environment seed for SimConfig::l1_bank_map: "quarter" (the architectural
// mapping) unless GPU_SIM_L1_BANK_MAP names the other supported mapping
// ("interleaved"). Unset or unrecognized => "quarter". Same mechanism as the
// flags above.
std::string l1_bank_map_env_default();

// Environment seed for SimConfig::l1_bank_packing: "phased" (the
// architectural fixed-phase walk) unless GPU_SIM_L1_BANK_PACKING names the
// other supported scheme ("dynamic"). Unset or unrecognized => "phased".
// Same mechanism as the flags above.
std::string l1_bank_packing_env_default();

// Environment seed for SimConfig::num_ldst_units: 8 (the architectural
// default, spec sec 5.1 -- a 4-cycle AGEN cadence) unless
// GPU_SIM_NUM_LDST_UNITS names another value in [1, 32]. Same
// default-initializer mechanism as the flags above, so the per-request
// address-generation occupancy (ceil(WARP_SIZE / num_ldst_units) cycles,
// the LSU front end's blocking cost per warp memory op) can be swept across
// every bench -- including the self-contained multi-launch ones -- with no
// per-bench wiring.
uint32_t num_ldst_units_env_default();

// Environment seeds for the idealized global load/store path
// (SimConfig::ideal_ldst_latency_cycles / ideal_ldst_interval_cycles), read
// from the fields' default initializers by the same mechanism as the flags
// above so a latency sweep reaches every bench -- including the
// self-contained multi-launch ones -- with no per-bench wiring.
// GPU_SIM_IDEAL_LDST_LATENCY is the agen-entry-to-writeback latency in
// cycles; 0 (unset, unparsable, or out of range) leaves the real memory
// system in place. GPU_SIM_IDEAL_LDST_INTERVAL is the black box's
// acceptance interval in cycles, defaulting to 6.
uint32_t ideal_ldst_latency_env_default();
uint32_t ideal_ldst_interval_env_default();

// Environment seed for SimConfig::sim_threads (GPU_SIM_THREADS),
// read from the field's default initializer by the same mechanism as the
// seeds above; the field states who pins it and why.
uint32_t sim_threads_env_default();

struct SimConfig {
    // Default DRAM burst size in bytes (BL8 x 32-bit). Named so the
    // dramsim3_request_fifo_depth default below can restate validate()'s
    // chunks-per-line term without duplicating the literal.
    static constexpr uint32_t kDefaultDramBytesPerBurst = 32;

    // Warp configuration
    uint32_t num_warps = 4;

    // §6.4 SM identity (multi-SM): this run's sm_id strap and the SM count.
    // The single-SM timing model executes one SM; a multi-SM workload runs
    // num_sms timing models in lockstep — one machine clock, one shared
    // memory image, the §4.9.1 sync node joining their grid barriers — while
    // the functional-only path runs them as sequential epoch slices.
    uint32_t sm_id = 0;
    uint32_t num_sms = 1;
    // Threads that run one simulation, the simulator's own included
    // (SimThreadPool): a multi-SM machine's SM ticks and the hbm_f2 DRAM
    // engine's channel ticks spread across them. A wall-time knob only:
    // every count runs the identical timing. Capped at the CPUs the process
    // may run on. Each extra thread spins between a cycle's parallel phases,
    // so runs that already fill the cores pin it to 1 through
    // sim_threads_env_default: the `check` / `check-long` targets and the
    // concurrent sweeps of tests/run_workload_benchmarks.sh and
    // tools/bench_compare.py.
    uint32_t sim_threads = sim_threads_env_default();
    // The thread count a run actually uses: sim_threads, or 1 while the
    // per-cycle text trace is on, since every SM writes it to stderr from
    // inside its tick.
    uint32_t effective_sim_threads() const { return trace_enabled ? 1 : sim_threads; }

    // ---- The per-SM external-memory port seam (spec §6.8) ----------------
    // In a multi-SM machine every SM's port fans out through its own port
    // splitter across mem_channels_per_sm channel backends, channel =
    // byte_address[mem_ch_sel_lsb +: log2(channels)]. A single SM has no
    // splitter (its port is the bus wrapper's own attach), and one channel is
    // the single port, so both leave the single-SM timing untouched.
    //
    // The defaults mirror the Verilated multi-SM machine the multi-SM
    // differential runs against: four channels per SM at 4 KB stripes
    // (`soc_top`'s simulation build sets CH_SEL_LSB = 12 so ordinary kernels
    // span channels; its deployment default is 29, the HBM target's 512 MB
    // pseudo-channel slices), each channel's slave model skewed
    // mem_channel_latency_skew_cycles slower than the one before it so the
    // splitter's reorder core is live on every run.
    uint32_t mem_channels_per_sm = 4;
    uint32_t mem_ch_sel_lsb = 12;
    uint32_t mem_channel_latency_skew_cycles = 7;
    // A calibration term added to every derived channel latency. The
    // simulator's latency is the whole request-to-completion figure, while
    // the Verilated harness's FIXED slave delay is the slave's alone, with
    // the SM-side transport's structural depth on top; the calibrated
    // harness derives its slave delay as L - 6 so the composed figure equals
    // the simulator's L, and then this term is 0. A harness that hands the
    // slave L verbatim shows every external read 6 cycles slower than the
    // simulator, which this term mirrors at 6.
    uint32_t mem_channel_latency_offset_cycles = 0;
    // Explicit per-channel read latencies (simulator units). Empty derives
    // external_memory_latency_cycles + offset + skew * c per channel;
    // non-empty must name exactly mem_channels_per_sm entries.
    std::vector<uint32_t> mem_channel_latency_cycles;
    // Cycles from a write's admission at a channel to its completion pulse
    // standing at the splitter. A local slave completes a posted write when
    // it accepts the burst's final beat — unrelated to the read latency —
    // three cycles after the admission beat (a burst is four beats, one per
    // cycle), and reports it on `wr_complete`, a registered sideband pulsed
    // the cycle after; the splitter's count falls at the end of that cycle.
    uint32_t mem_channel_write_complete_cycles = 4;
    // The splitter's posted-write admission bound (`MAX_OUTSTANDING_WR`).
    uint32_t mem_splitter_max_outstanding_writes = 16;
    // The soc composition's per-SM seam ranks (`soc_top`'s LINK_* parameters,
    // spec §6.8): register ranks per direction of the memory link in front
    // of each SM's port and of the control-plane pipes (the RTL defines the
    // pipes' depth AS the link's, so one key sets both), and the link's
    // far-end command FIFO depth (a power of two in [2, 32], `fifo_mlab`'s
    // range) and stop threshold in beats. They apply wherever the soc seam
    // does (mem_port_link.h's soc_seam_applies()): every
    // multi-SM machine and a lone SM over `hbm_f2`, which models the CL core.
    uint32_t soc_link_stages = 2;
    uint32_t soc_link_fifo_depth = 16;
    uint32_t soc_link_stop_at = 10;

    // The per-channel read latency list the splitter's channels are built
    // at: the explicit list when given, else the derived one.
    std::vector<uint32_t> mem_channel_latencies() const;

    // Instruction memory (default 32 KB = 8192 instructions; -DGPU_INSTR_MEM_BYTES overrides)
    uint32_t instruction_mem_size_bytes = GPU_INSTR_MEM_BYTES;

    // Pipeline
    uint32_t instruction_buffer_depth = 3;
    // The value both round-robin pointers -- the fetch stage's (sec 4.2) and
    // the issue stage's (sec 4.3) -- hold on the first cycle after launch,
    // modulo MAX_WARPS (the physical warp count both pointers walk; a partial
    // launch leaves the unlaunched warps inactive and skipped). In hardware
    // the pointers free-run from reset, so the phase a launch lands on is a
    // platform property: the sm_top harness's launch lands
    // (2052 + image words + 6 x launched warps + the TMEM zero sweep) cycles
    // after reset. 0 = both scans start at warp 0.
    uint32_t rr_launch_phase = 0;
    // 4 = the RTL multiply_unit's shipped depth: the wrapper's operand,
    // partial-product and fabric combined-product registers plus the result
    // rank (spec §4.6 — the 3-stage form does not close 150 MHz).
    uint32_t multiply_pipeline_stages = 4;
    // Physical multiply lanes (spec sec 4.4). Narrower than the warp: a warp
    // drains through in ceil(WARP_SIZE / num_multiply_lanes) groups, which
    // sets both the consecutive-MUL issue spacing and the lane-drain tail of
    // the writeback offset. Must divide WARP_SIZE. Default 4 — scalar MUL
    // traffic does not justify a warp-wide bank of 32x32 multipliers (~the
    // DSP budget of the whole systolic array); the tensor core carries the
    // GEMM-heavy math.
    uint32_t num_multiply_lanes = 4;

    // Warp divergence (spec sec 2.6). Per-warp reconvergence-stack depth: the
    // number of parked-group entries a warp may hold before a divergent branch
    // overflows (a fatal panic). Each live entry parks at least one lane
    // disjoint from the active set, so at most 31 can be live at once (32 lanes,
    // active set non-empty); the default 32 covers the worst case — a ragged
    // loop whose 32 lanes each exit in a different iteration.
    uint32_t divergence_stack_depth = 32;

    // Load/Store
    uint32_t num_ldst_units = num_ldst_units_env_default();
    uint32_t addr_gen_fifo_depth = 4;
    // Load gather buffers per resident warp (spec sec 5.2.1). The file holds
    // num_warps * gather_entries buffers, indexed by the flat row
    // (warp_id, entry) = warp_id * gather_entries + entry, and the entry index
    // rides the claim and every line request's tag. It is a warp's load
    // parallelism budget in both places it is read: the coalescing unit
    // refuses to pull a load whose warp's entry set is full, and the
    // scheduler's per-warp LSU-outstanding gate refuses to issue a global
    // memory op at `outstanding == gather_entries` (sec 4.3). Legal range
    // [1, 255] -- the per-warp outstanding counter is 8-bit.
    uint32_t gather_entries = 4;

    // Idealized global load/store path (a sensitivity-study knob, not a
    // buildable design point). When ideal_ldst_latency_cycles is non-zero the
    // whole global memory pipeline behind address generation — coalescer, L1,
    // MSHRs, and the external-memory backend — is replaced by a black box
    // that accepts one warp memory op every ideal_ldst_interval_cycles cycles
    // and presents each load's writeback ideal_ldst_latency_cycles cycles
    // after the op entered address generation. Everything upstream (AGEN
    // occupancy, the addr-gen FIFO and its issue gate) and everything
    // downstream (gather buffers, writeback arbiter, scoreboard) is unchanged,
    // as is the shared-memory scratchpad path and the copy engine, so a sweep
    // isolates the machine's tolerance of load latency at a fixed memory
    // throughput. Zero (the default) selects the real memory system.
    uint32_t ideal_ldst_latency_cycles = ideal_ldst_latency_env_default();
    uint32_t ideal_ldst_interval_cycles = ideal_ldst_interval_env_default();

    // Cache
    uint32_t l1_cache_size_bytes = 32768;
    uint32_t cache_line_size_bytes = 128;
    uint32_t num_mshrs = 4;
    uint32_t write_buffer_depth = write_buffer_depth_env_default();
    // Lanes the shared lane<->line network moves per beat (spec §5.3.1 *Port
    // model*). Every operation that crosses the lane/line boundary — hit
    // extraction, fill extraction, secondary drain, store compose — occupies
    // the network for a whole number of consecutive beats with no
    // population-dependent early exit: a one-lane drain never costs less
    // than a whole-warp crossing. Must divide WARP_SIZE.
    //
    // The architectural value is 8, matching the address-generation cadence
    // (§5.1): AGEN feeds the LSU at 8 lanes/cycle, so a wider network is
    // burst capacity only, and the banked quarter port below is defined only
    // at this width. WARP_SIZE degenerates to one beat per operation — the
    // network moves a whole warp per cycle and every crossing completes the
    // cycle it is granted, so the beat counter never holds a grant back; it
    // is the regression anchor for that single-cycle model, and requires
    // l1_banked_line_port = false.
    uint32_t line_port_beat_lanes = 8;
    // The banked lane<->line datapath (spec §5.3.1 *Port model*), the
    // architectural model and the default. The 128-byte line is
    // kL1LineBanks (4) 32-byte quarter banks, and the network serves up to
    // line_port_beat_lanes (8) lanes of arbitrary gather/scatter against a
    // SINGLE quarter per beat, so a hit extraction, store compose,
    // write-around compose, or secondary drain occupies the network for a
    // request-dependent beat count N determined by l1_bank_packing below.
    // The whole-warp 4-beat crossing is the FLOOR under either packing
    // scheme — there is no population-dependent early exit — so quarter
    // spreading only ever adds beats. Fills install the whole line at the
    // fixed 4 beats (a fill is a store whose data comes from memory).
    //
    // Setting false charges the unconditional whole-line port —
    // every crossing exactly WARP_SIZE / line_port_beat_lanes beats — which
    // is kept as the regression anchor and the A/B baseline. Requires
    // line_port_beat_lanes == 8 when true (the banked port is definitionally
    // 8-lane, and the floor/fill charge must equal
    // WARP_SIZE / line_port_beat_lanes).
    bool l1_banked_line_port = l1_banked_line_port_env_default();
    // Line-byte -> bank mapping for the banked port above (and for the
    // always-on would-cost counters): "quarter" = contiguous 32-byte
    // quarters (bank = addr bits [6:5]), the architectural mapping;
    // "interleaved" = word-interleaved (bank = addr bits [3:2]), kept for
    // A/B. With one quarter served per beat, concentration is cheap and
    // thin spreading is expensive, so the two mappings penalize different
    // access patterns. Measured caveat: under the phased walk the
    // interleaved mapping is catastrophic (a unit-stride phase spans all
    // four banks — 16 beats per request), so the banked+phased port is
    // only viable with "quarter".
    std::string l1_bank_map = l1_bank_map_env_default();
    // Beat-formation scheme for the banked port above. "phased" (the
    // architectural scheme, and the default): beats follow the FIXED lane
    // phases (lanes 0-7, 8-15, 16-23, 24-31, visited in ascending order)
    // with no cross-phase repacking hardware; a phase whose active lanes
    // span multiple quarters serializes one beat per touched quarter in
    // ascending quarter order, and an empty or single-quarter phase costs
    // its one beat (no early exit) — the charge is
    // N = sum over the 4 phases of max(1, quarters touched), in [4, 16].
    // "dynamic": beats are arbitrarily elected 8-lane single-quarter
    // groups — the charge is max(4, sum over quarters of
    // ceil(lanes_in_quarter / 8)), the beat lower bound an ideal
    // cross-phase repacker could achieve — the A/B scheme, not built in
    // hardware. Only consulted when l1_banked_line_port is set; the
    // always-on packing counters record both schemes regardless.
    std::string l1_bank_packing = l1_bank_packing_env_default();

    // Lookup table / SFU
    uint32_t lookup_table_entries = 1024;
    // Physical SFU lanes (spec sec 2.3/4.6). Like num_multiply_lanes, the unit
    // is narrower than the warp: a warp drains through in
    // ceil(WARP_SIZE / num_sfu_lanes) group cycles, and the per-warp occupancy
    // is that plus the 8-stage lane pipeline (SFU_PIPE_DEPTH). Must divide
    // WARP_SIZE. Default 2 (one private segment-table copy + one DSP per lane).
    uint32_t num_sfu_lanes = 2;

    // Tensor core (weight-stationary systolic array, spec sec 2.2/4.6.1/7.1)
    // K = M = N = tensor_array_dim (fixed 16 in v1: square tiles only).
    uint32_t tensor_array_dim = 16;
    // Extra pipeline stages inside each PE's multiply-accumulate path, beyond
    // the single psum hop register the systolic dataflow itself requires
    // (spec sec 4.6.1). This is a rigid feed-forward delay, NOT a per-PE
    // compounding one: it shifts every output row commit by the same amount
    // and leaves the tile cadence at tensor_array_dim cycles.
    //
    // Default 3 is the RTL's fit-proven MAC pipeline (rtl/prim/
    // prim_mult8_s_p2.sv + the fabric product re-register): the 2-stage form
    // missed the 150 MHz SDC by -0.243 ns on the slow corner and the third
    // stage recovered +0.338 ns, closing all four corners at 112/112 DSPs.
    // Setting 0 recovers the broadcast-style S + 2*dim + 1 arithmetic
    // ONLY in combination with a non-standard dataflow; under the shipped
    // standard column-flow array the floor is the 2*dim entry->commit
    // traversal (see compute_completion()).
    uint32_t tensor_mac_pipeline_depth = 3;
    // Register stages on the array's operand BEAT BUSES, at the array's own
    // edge, between the operand staging buffer's read-out and the PE grid
    // (spec sec 4.6.1). Like tensor_mac_pipeline_depth it is a rigid
    // feed-forward shift: it delays every output row by the same amount and
    // leaves the tile cadence at tensor_array_dim cycles.
    //
    // Default 1 is the shipped array's input stage. It exists so the
    // cross-module hop from the staging buffer's read-out flops terminates at
    // the array's edge flop and the tensor_array_dim-wide operand broadcast
    // runs entirely inside the array's own placement domain; taken
    // combinationally the hop misses the SDC once the cluster's placement
    // pulls the two endpoints apart. Both buses take the same stage, so the
    // activation stream's +1 offset from the weight stream is untouched.
    uint32_t tensor_array_input_stage_depth = 1;
    // Read-out depth of the operand staging buffer's array-facing ports (spec
    // sec 4.6.1): a tile row indexed at cycle X is on the read port at
    // X + tensor_stage_readout_depth, so the streamer drives an operand beat's
    // index that many cycles before the beat. Default 3 = the shipped buffer's
    // INDEX CAPTURE -> SELECT -> MUX stages, which is what lets the index port
    // register the sequencer's address on arrival instead of feeding a
    // cross-module combinational leg into the select decode.
    //
    // The beat cycles themselves are pinned to the tile's start, not to the
    // index, so a deeper read-out moves only the index earlier and costs no
    // cycle -- except at a geometry where a fill is SHORTER than the read-out
    // depth, where the residency lookahead clamps at the fill's first read and
    // a residency-bound start pays the difference (compute_stage_fill_ready()).
    uint32_t tensor_stage_readout_depth = 3;
    // TMEM accumulate read-modify-write pipeline depth: the cycles between an
    // output row EXITING the array (its old-value TMEM read address being
    // presented) and the accumulated sum being PRESENTED at the TMEM write
    // port (spec sec 4.6.1, 7.1). TMMA is `+=`, so the array writeback is an
    // RMW against the row-parity TMEM slices, not a plain write.
    //
    // Default 3 is the RTL datapath's stage count: read address presented (c0)
    // -> RAM q registered (c1) -> the 16 wrapping INT32 adds, sum registered
    // (c2) -> write presented (c3). An ODD depth is what keeps the RMW's own
    // read and write on OPPOSITE row parities every cycle, since consecutive
    // output rows alternate parity.
    //
    // It is a rigid feed-forward shift, exactly like tensor_mac_pipeline_depth
    // above: it moves every output row's write (and hence TMMA completion,
    // which fires the cycle the op's FINAL TMEM write is presented) by the same
    // amount and leaves the tile cadence at tensor_array_dim cycles. It also
    // sets the accumulate-read window the scheduler's TMEMRD parity issue gate
    // (spec sec 4.3) projects forward.
    uint32_t tmem_rmw_pipeline_depth = 3;
    // Tensor Memory (TMEM) row count. 32 banks (columns) x 32-bit x
    // tmem_rows; validate() rejects tmem_rows > 4096, the range spanned by
    // the 12-bit imm12 TMEM row index. Default 512 rows = 64 KB (32 banks x
    // 512 x 32b) — two M10Ks per bank (spec 7.1, resources/
    // fpga_resource_budget.md). That is twice the 256 rows the recommended
    // 64x128 matmul SM tile occupies (8 warps x 32 rows, spec 9.1): the second
    // half gives every warp a SECOND accumulator region, so an epilog can read
    // one parity's retired rows while the array accumulates the next SM tile
    // into the other.
    uint32_t tmem_rows = 512;
    // Depth of the single FIFO holding all in-flight TMMA/TMEMLD/TMEMZ ops
    // (from every warp) inside the tensor orchestrator. Default 128: the
    // wait_group double-buffered matmul keeps up to two 16-op batches per warp
    // in flight (8 warps x 32 = 256 nominal, but the array drains one batch
    // while the next queues, and sweeping this depth found 128 optimal —
    // deeper adds no occupancy, and a depth of 16 throttles issue and idles
    // the array ~26k cycles/prefill). validate() caps at 255
    // (per-warp outstanding-tensor counters are 8-bit).
    uint32_t tensor_fifo_depth = 128;
    // SMEM -> array operand staging buffer (spec sec 4.6.1). Capacity in
    // tile-PAIR slots; one slot holds one TMMA's activation tile plus its
    // weight tile (2 x tensor_array_dim^2 bytes = 512 B at the default
    // geometry). Default 2 = ~1 KB: one pair streaming into the array while
    // the next pair fills from SMEM, which is the double buffering that keeps
    // the steady-state cadence at tensor_array_dim cycles/tile. A value of 1
    // serializes fill behind stream (an A/B knob, not a supported operating
    // point); validate() rejects 0.
    uint32_t tensor_stage_pair_slots = 2;
    // Depth of the copy engine's single command FIFO, holding every enqueued-
    // but-incomplete CPASYNC descriptor from every warp (spec sec 4.6.2).
    // validate() enforces [1, 255]: the FIFO-occupancy issue gate is the only
    // bound on one warp's outstanding-copy count and the per-warp counter is
    // 8-bit -- the identical coupling tensor_fifo_depth has.
    uint32_t copy_fifo_depth = 16;
    // The copy engine's 128-B line buffers (spec sec 4.6.2). A buffer is
    // claimed when its line read issues and released only when the row it
    // covers has been WRITTEN, so this bounds RESIDENT lines rather than
    // outstanding reads -- and, through that, the longest legal descriptor row
    // (spec sec 2.7.2). Deliberately above num_mshrs (default 4): staging
    // concurrency is decoupled from the cache's miss parallelism. It is also
    // the WIDTH of the engine's response-id range
    // [num_mshrs, num_mshrs + copy_engine_max_inflight) (spec sec 5.3.4) and a
    // term in the DRAMSim3 request-FIFO capacity bound (spec sec 5.6).
    // validate() enforces >= 1 and a power of two (the buffers are allocated
    // from a ring whose RTL pointer wraps on its own carry).
    uint32_t copy_engine_max_inflight = 16;
    // Width of the transport's read-id field (spec sec 5.3.4, sec 5.6 signal
    // table `mem_req_id`). RESTATES the RTL's lsu_pkg::MEM_ID_W at the
    // shipped budget: the two id ranges above share this one field, so
    // validate() rejects num_mshrs + copy_engine_max_inflight above
    // 2^kMemReadIdBits -- a wider budget would alias ids in the RTL (the copy
    // engine recovers its slot as id - num_mshrs in this width) rather than
    // fail.
    static constexpr uint32_t kMemReadIdBits = 5;

    // Shared memory (scratchpad)
    // The per-SM scratchpad backing SHLD/SHST. Word-only, 4-byte aligned;
    // bank = (byte_addr >> 2) & (banks-1) (so consecutive words fall in
    // consecutive banks). The default 8192 words = 32 KB — holds the recommended
    // 64x128 matmul SM tile's double-buffered A+B strips (24 KB, spec 9.1).
    uint32_t shared_mem_size_words = 8192;
    // Depth of the SECOND cross-stage decoupling FIFO between the AGU and the
    // SharedMemoryUnit (mirrors addr_gen_fifo_depth for the global path).
    uint32_t shared_mem_fifo_depth = 4;
    // Bank count; must be a power of two and <= WARP_SIZE. The default 16
    // serves a warp in WARP_SIZE / banks = 2 lane phases (low half first,
    // spec sec 5.7): a butterfly-routable access costs one bank cycle per
    // phase, anything else drains word-serially. Under the legacy
    // conflict-degree charge (shared_mem_fixed_mapping = false) conflicts
    // serialize to (max distinct words per bank) cycles instead
    // (broadcast-aware: same-word lanes merge).
    uint32_t shared_mem_banks = smem_banks_env_default();
    // Fixed per-warp BRAM latency added on top of the bank-conflict count.
    uint32_t shared_mem_bram_latency_cycles = 1;
    // Simple-dual-port (1R1W) scratchpad banks (spec sec 5.7). When true
    // (default -- FPGA BRAMs provide 1R1W natively), the tensor streamer's
    // ownership grant covers only the banks' READ ports: SHST drains on the
    // independent write ports concurrently with an active stream, while SHLD
    // still waits. False models a single shared read/write port per bank,
    // kept for A/B comparison.
    bool shared_mem_dual_port = true;
    // The fixed bank->slot scratchpad datapath charge (spec sec 5.7, the
    // architectural model): one shared row address per bank per phase plus a
    // butterfly routing network, so an access the network can route costs
    // WARP_SIZE / shared_mem_banks bank cycles (one per lane phase; 2 at the
    // 16-bank default) and anything else is served word-serially at one
    // distinct word per cycle (smem_fixed_mapping_fast_path() /
    // smem_distinct_word_count(), shared_memory_unit.h). False charges the
    // legacy bank-conflict degree instead, retained for A/B comparison. The
    // fast/slow split is counted either way (shared_mem_fixed_fast_accesses
    // and peers), so only the charge changes. Seeded from
    // GPU_SIM_SMEM_FIXED_MAPPING; a field assignment made after construction
    // takes precedence over the environment.
    bool shared_mem_fixed_mapping = smem_fixed_mapping_env_default();

    // External memory
    // Default chosen to match the weighted-mean DRAMSim3 read latency across
    // the workload benchmark suite (DDR3-800 DE-10 Nano config), so the fixed
    // backend approximates the DDR3 backend's average per-request cost. Sweep
    // the suite under both backends and recompute if the suite or DDR3 config
    // changes materially.
    uint32_t external_memory_latency_cycles = 17;
    // Cycles from a write's admission at the single port to its completion.
    // Avalon-MM posts writes (§5.6.1): a write is complete when the wrapper
    // accepts its burst's final beat, and the SM-side transport is idle the
    // cycle after. The fixed backend's admission stands for the transport's
    // command register (the cache's write buffer is the transport's write
    // queue, its drain the queue's hand-off), so the completion follows the
    // admission by the wrapper's command rank plus the burst's remaining
    // beats: LINE_BEATS = 4 cycles, independent of the read latency. The
    // same burst holds the port for those four cycles, so writes leave the
    // single port one burst per five cycles (§5.6).
    uint32_t external_memory_write_complete_cycles = 4;
    uint32_t external_memory_size_bytes = 64 * 1024 * 1024;  // 64 MB

    // External-memory backend selection.
    //   "fixed"    — FixedLatencyMemory (default; used by all unit tests)
    //   "dramsim3" — DRAMSim3Memory backed by the DE-10 Nano DDR3 model
    std::string memory_backend = "fixed";
    std::string dramsim3_config_path = "";
    std::string dramsim3_output_dir = "/tmp/dramsim3";
    double      fpga_clock_mhz = 150.0;
    double      dram_clock_mhz = 400.0;             // DDR3-800 I/O = 400 MHz
    // Sized to exactly absorb both read requesters' and the write buffer's
    // worst-case simultaneous in-flight submits:
    // (num_mshrs + copy_engine_max_inflight + write_buffer_depth) *
    // chunks_per_line (spec sec 5.6). validate() rejects any value below this
    // minimum. The default IS that minimum, computed from the three clients'
    // own defaults (4 MSHRs + 16 copy-engine line buffers + the write-buffer
    // depth, chunked by 4 = 96 at stock settings) so a swept
    // write_buffer_depth carries the request FIFO with it. Sizing larger than
    // the minimum is wasteful -- the three clients together cannot produce
    // more outstanding chunks than the architectural sum.
    uint32_t    dramsim3_request_fifo_depth =
        (num_mshrs + copy_engine_max_inflight + write_buffer_depth) *
        (cache_line_size_bytes / kDefaultDramBytesPerBurst);
    uint32_t    dramsim3_bytes_per_burst = 32;      // BL8 x 32-bit = 32 B
    // Synthetic write-commit latency, in DRAM cycles (tCK). NO-OP against the
    // current ack anchor, retained as a configuration key: spec sec 5.6.1
    // posts writes and synthesizes no durability signal, so DRAMSim3Memory
    // releases a write's ack when that write's FINAL BEAT has been accepted
    // and counts no commit window on top. The ack still retires the write from
    // the backend's outstanding-write list, which gates kernel completion
    // (sec 6) and the external port's same-address read hold (sec 5.6.1);
    // what changed is where it is anchored. DRAMSim3's own write callback is
    // still unusable for it -- it models a posted write at submit+1 and folds
    // same-line writes, so it is neither 1:1 with write-throughs nor
    // acceptance-faithful. The value still sizes the write-ack queue's
    // capacity bound, where it stays a safe over-estimate.
    uint32_t    dramsim3_write_commit_latency_tck = 30;

    // ---- The F2 HBM memory path (memory_backend "hbm_f2") ----------------
    // The deployment target's memory path behind the per-SM port splitter
    // (spec §5.6.2's simulator mirror, timing/hbm_f2.h): one Avalon->AXI3
    // bridge model per channel with its two clock crossings, one shared
    // fabric — the CL package's per-plane register slices, the HBM IP's
    // ports and the pseudo-channels as one DRAMSim3 engine. Selecting it on
    // the command line or in a JSON config sets fpga_clock_mhz to 250 and
    // dram_clock_mhz to 900 (the shell's SM clock and the HBM2 stacks' 1800 MT/s)
    // unless either is named explicitly; the `fixed` and `dramsim3`
    // defaults above are untouched. The splitter is built at every SM
    // count, the single-SM CL core included.
    //
    // The pseudo-channel model ini (the HBM2 shape: 32 x 512 MB, 64-bit,
    // BL 4). The compiled-in default is the tree's own file.
    std::string hbm_config_path = GPU_SIM_HBM_F2_INI_PATH;
    // "dramsim3" — the pseudo-channels as a DRAMSim3 engine (the deployment
    // model); "axi_fixed" — a per-port fixed-latency AXI3 slave, the
    // calibration twin of the Verilated CL core's slave models.
    std::string hbm_fabric_model = "dramsim3";
    double      axi_clock_mhz = 450.0;             // the HBM IP's AXI clock
    // The port splitter's shape on this target: channels per SM and the
    // address bit the channel field starts at (29 = the 512 MB
    // pseudo-channel slices, the deployment default; 12 stripes a small
    // footprint across channels, the local Verilated build's shape).
    uint32_t    hbm_channels_per_sm = 4;
    uint32_t    hbm_ch_sel_lsb = 29;
    // The §5.6.2 slice map: "local" is the committed deployment placement
    // (spec §6.8) -- SM s's lower-half slices on its own segment,
    // hbm_channels_per_sm * s + c, except slice 0 (channel 0, lower half),
    // which holds the kernel runtime image and is mapped identically on every
    // SM, on the first pseudo-channel no SM's segment owns, with the upper
    // halves shared on the pseudo-channels after it; "identity" is the
    // control plane's reset default, half * channels + c for every SM. At one
    // SM the two coincide. "local" is defined at the pseudo-channel slice
    // grain, so a multi-SM run under it requires hbm_ch_sel_lsb == 29.
    // "passthrough" is the bridge's SLICE_REMAP = 0 build, the Verilated CL
    // core's: the AXI address is the SM address zero-extended, so SM address
    // bits [31:29] name the pseudo-channel (0 below 512 MB).
    std::string hbm_slice_map = "local";
    // Pseudo-channels the DRAM engine instantiates (a power of two; every
    // pseudo-channel the slice map names for a slice the functional memory
    // can address must exist). Fewer channels tick faster; 32 is the device.
    uint32_t    hbm_dram_channels = 32;
    // AXI-domain register slices per direction between the bridge and the
    // IP (the CL package's one slice per plane, outside the Verilated CL
    // core; its harness's HBM fabric mode models it from this knob); 0 for a
    // bridge wired straight to a slave.
    uint32_t    hbm_reg_slice_axi = 1;
    // The bridge's command crossings (rtl/core/avl_axi3_bridge.sv: AR 4,
    // AW 4, W 8) and the crossing latency in destination cycles (fifo_async:
    // 2 synchronizer edges + 1 registered non-empty + 1 RAM read + 1
    // capture).
    uint32_t    hbm_bridge_ar_depth = 4;
    uint32_t    hbm_bridge_aw_depth = 4;
    uint32_t    hbm_bridge_w_depth = 8;
    uint32_t    hbm_cdc_latency_cycles = 5;
    // AXI ticks the HBM controller adds beyond the DRAM engine's own timing
    // from a returned column to its R beat, and from a burst's last accepted
    // chunk to its BRESP. The read figure is calibrated, the write-response
    // figure an assumption (resources/aws_f2_target.md, Calibration basis).
    uint32_t    hbm_ip_read_latency_axi = 43;
    uint32_t    hbm_ip_write_resp_latency_axi = 43;
    // The axi_fixed model's per-port slave: first R beat base + skew * c
    // AXI ticks after the AR, BRESP base + skew * c after the burst.
    uint32_t    hbm_axi_fixed_read_latency_axi = 17;
    uint32_t    hbm_axi_fixed_read_skew_axi = 7;
    uint32_t    hbm_axi_fixed_bresp_latency_axi = 2;
    uint32_t    hbm_axi_fixed_bresp_skew_axi = 1;

    // Kernel arguments — loaded into x1..x6 of every lane at kernel launch.
    std::array<uint32_t, 6> kernel_args{};
    uint32_t start_pc = 0;

    // Simulation options
    bool trace_enabled = false;
    bool functional_only = false;
    // Make the same-warp TMEMRD hazard checker FATAL instead of merely
    // counted. The checker (TmemHazardTracker, timing model only -- pure
    // simulator instrumentation, no RTL analog) flags a TMEMRD that reads a
    // TMEM row one of the issuing warp's own not-yet-retired TMMA/TMEMLD/
    // TMEMZ ops will write. The functional model executes at issue in program
    // order and would return the "right" value regardless, so on real
    // hardware this is silent numerical corruption; the checker is the only
    // thing that can see it. Hardware has no TMEMRD issue gate (spec sec 4.3):
    // ordering a same-warp readback is software's TWAIT discipline, so a
    // detected violation is a kernel bug, not a tuning datum. Default TRUE --
    // a development simulator fails loudly. Set false (JSON
    // "tmemrd_hazard_fatal": false, or --tmemrd-hazard-fatal=false) to let a
    // run continue and merely count (Stats::tmemrd_hazard_violations).
    bool tmemrd_hazard_fatal = true;

    void validate() const;

    static SimConfig from_json(const std::string& path);
    void apply_cli_overrides(int argc, char* argv[]);

private:
    // The hbm_f2 clock rule shared by both parsers: once the backend is
    // named, an unnamed fpga_clock_mhz becomes 250 and an unnamed
    // dram_clock_mhz 900.
    void apply_hbm_f2_clock_defaults(bool fpga_named, bool dram_named);
};

} // namespace gpu_sim
