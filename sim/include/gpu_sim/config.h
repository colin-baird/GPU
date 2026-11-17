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

// Environment seeds. Each *_env_default() is called from its SimConfig field's default
// initializer, so every SimConfig built anywhere in the tree -- including the ones the
// self-contained multi-launch benches construct themselves -- picks an override up with no
// per-bench wiring. An unset, unparsable or out-of-range value yields the default.

// GPU_SIM_SMEM_FIXED_MAPPING seeds shared_mem_fixed_mapping: true (spec sec 5.7) unless
// "0", which selects the bank-conflict-degree charge for A/B comparison.
bool smem_fixed_mapping_env_default();

// GPU_SIM_SHARED_MEM_BANKS seeds shared_mem_banks: 16 (spec sec 5.7), or another power of
// two in [1, WARP_SIZE].
uint32_t smem_banks_env_default();

// GPU_SIM_WRITE_BUFFER_DEPTH seeds write_buffer_depth: 4 (spec sec 5.3.2), or another value
// in [1, 256]. dramsim3_request_fifo_depth's default is derived from the field, so a swept
// depth stays consistent with validate().
uint32_t write_buffer_depth_env_default();

// GPU_SIM_L1_BANKED_LINE_PORT seeds l1_banked_line_port: true (the banked quarter-bank
// lane<->line port, spec sec 5.3.1) unless "0", which selects the unconditional whole-line
// port, the regression anchor and A/B baseline.
bool l1_banked_line_port_env_default();

// GPU_SIM_L1_BANK_MAP seeds l1_bank_map: "quarter" (the architectural mapping) unless
// "interleaved".
std::string l1_bank_map_env_default();

// GPU_SIM_L1_BANK_PACKING seeds l1_bank_packing: "phased" (the architectural fixed-phase
// walk) unless "dynamic".
std::string l1_bank_packing_env_default();

// GPU_SIM_NUM_LDST_UNITS seeds num_ldst_units: 8 (spec sec 5.1, a 4-cycle AGEN cadence), or
// another value in [1, 32]. A warp memory op occupies AGEN for
// ceil(WARP_SIZE / num_ldst_units) cycles.
uint32_t num_ldst_units_env_default();

// The idealized global load/store path. GPU_SIM_IDEAL_LDST_LATENCY seeds
// ideal_ldst_latency_cycles, the agen-entry-to-writeback latency in [0, 4096]; 0 leaves the
// real memory system in place. GPU_SIM_IDEAL_LDST_INTERVAL seeds ideal_ldst_interval_cycles,
// the black box's acceptance interval: 6, or another value in [1, 4096].
uint32_t ideal_ldst_latency_env_default();
uint32_t ideal_ldst_interval_env_default();

// GPU_SIM_THREADS seeds sim_threads: 4, or another value in [1, 32]. The field states who
// pins it and why.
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
    // Host threads for one simulation (SimThreadPool), capped at the usable CPUs; wall
    // time only, every count gives identical timing. Extra threads spin between a
    // cycle's phases, so gates and concurrent bench sweeps pin it to 1 via GPU_SIM_THREADS.
    uint32_t sim_threads = sim_threads_env_default();
    // The thread count a run actually uses: sim_threads, or 1 while the
    // per-cycle text trace is on, since every SM writes it to stderr from
    // inside its tick.
    uint32_t effective_sim_threads() const { return trace_enabled ? 1 : sim_threads; }

    // ---- Per-SM port seam (spec §6.8) --------------------------------------
    // In a multi-SM machine each SM's port fans out through a splitter over
    // mem_channels_per_sm channels, channel = byte_address[mem_ch_sel_lsb +: log2(channels)];
    // a single SM has no splitter. Defaults mirror the Verilated multi-SM build (soc_top's
    // simulation CH_SEL_LSB = 12), channels skewed mem_channel_latency_skew_cycles apart.
    uint32_t mem_channels_per_sm = 4;
    uint32_t mem_ch_sel_lsb = 12;
    uint32_t mem_channel_latency_skew_cycles = 7;
    // Added to every derived channel latency: 0 against a harness whose slave delay is
    // calibrated as L - 6 (SmTopHarness), 6 against one that hands the slave L verbatim.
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
    // the pointers free-run from reset, so the phase a launch lands on is set
    // by the host's load sequence before it (SmTopHarness::bring_up() through
    // launch()). 0 = both scans start at warp 0.
    uint32_t rr_launch_phase = 0;
    // 4 = the RTL multiply_unit's depth: the wrapper's operand,
    // partial-product and fabric combined-product registers plus the result
    // rank (spec §4.6).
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
    // Lanes the lane<->line network moves per beat (spec §5.3.1); every crossing takes
    // whole beats, no early exit. Must divide WARP_SIZE. 8 is architectural (the AGEN
    // cadence, §5.1) and the only width the banked port supports; WARP_SIZE is the
    // one-beat regression anchor and requires l1_banked_line_port = false.
    uint32_t line_port_beat_lanes = 8;
    // True: the banked quarter-bank port (spec §5.3.1), charging l1_bank_packing's beat
    // count with a floor of 4; fills cost a fixed 4. False: every crossing costs
    // WARP_SIZE / line_port_beat_lanes beats, the regression anchor and A/B baseline.
    // True requires line_port_beat_lanes == 8.
    bool l1_banked_line_port = l1_banked_line_port_env_default();
    // Line-byte -> bank map for the banked port and the always-on would-cost counters:
    // "quarter" (bank = addr[6:5], architectural) or "interleaved" (bank = addr[3:2],
    // A/B; under the phased walk a unit-stride request costs 16 beats).
    std::string l1_bank_map = l1_bank_map_env_default();
    // Beat formation for the banked port: "phased" (architectural) charges each fixed
    // 8-lane phase max(1, quarters touched) beats, N in [4, 16]; "dynamic" (A/B, not
    // built) charges max(4, sum of ceil(lanes_in_quarter / 8)). Read only when
    // l1_banked_line_port is set.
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
    // Extra MAC stages per PE beyond the psum hop (spec §4.6.1): a rigid shift of every
    // output-row commit, cadence stays tensor_array_dim cycles. Default 3 matches the RTL
    // MAC pipeline (rtl/prim/prim_mult8_s_p2.sv plus the fabric product re-register).
    uint32_t tensor_mac_pipeline_depth = 3;
    // Register stages on both operand beat buses at the array's edge (spec §4.6.1): a
    // rigid shift of every output row, cadence and the activation stream's +1 offset
    // unchanged. Default 1 matches the RTL array's input stage.
    uint32_t tensor_array_input_stage_depth = 1;
    // Read-out depth of the staging buffer's array-facing ports (spec §4.6.1): a row
    // indexed at cycle X is on the port at X + depth. Default 3 matches the RTL buffer's
    // index-capture -> select -> mux stages. Costs cycles only where a fill is shorter
    // than the depth (TensorUnit::compute_stage_fill_ready()).
    uint32_t tensor_stage_readout_depth = 3;
    // Cycles from an output row's TMEM old-value read to its accumulated write (spec
    // §4.6.1, §7.1); a rigid shift of every row write and of TMMA completion, and the
    // window the TMEMRD parity gate projects (§4.3). An odd depth keeps the RMW's read
    // and write on opposite row parities; default 3 matches the RTL.
    uint32_t tmem_rmw_pipeline_depth = 3;
    // TMEM rows (32 banks x 32 bit, spec §7.1); validate() rejects > 4096, the imm12 range.
    // Default 512 = twice the 64x128 tile's 256 rows (spec §9.1), giving each warp two
    // accumulator regions.
    uint32_t tmem_rows = 512;
    // Depth of the single FIFO holding all in-flight TMMA/TMEMLD/TMEMZ ops
    // (from every warp) inside the tensor orchestrator. Default 128: the
    // wait_group double-buffered matmul keeps up to two 16-op batches per warp
    // in flight (8 warps x 32 = 256 nominal, but the array drains one batch
    // while the next queues). validate() caps at 255
    // (per-warp outstanding-tensor counters are 8-bit).
    uint32_t tensor_fifo_depth = 128;
    // Operand staging buffer capacity in tile-pair slots, one TMMA's activation plus
    // weight tile each (spec §4.6.1). Default 2 double-buffers fill against stream;
    // 1 serializes them (A/B only); validate() rejects 0.
    uint32_t tensor_stage_pair_slots = 2;
    // Depth of the copy engine's single command FIFO, holding every enqueued-
    // but-incomplete CPASYNC descriptor from every warp (spec sec 4.6.2).
    // validate() enforces [1, 255]: the FIFO-occupancy issue gate is the only
    // bound on one warp's outstanding-copy count and the per-warp counter is
    // 8-bit -- the identical coupling tensor_fifo_depth has.
    uint32_t copy_fifo_depth = 16;
    // Copy-engine line buffers, held until their row is written, so they bound resident
    // lines and the longest descriptor row (spec §4.6.2, §2.7.2) and size the response-id
    // range [num_mshrs, num_mshrs + this) (§5.3.4); validate(): >= 1, a power of two.
    uint32_t copy_engine_max_inflight = 16;
    // Read-id field width, restating lsu_pkg::MEM_ID_W; validate() rejects
    // num_mshrs + copy_engine_max_inflight above 2^kMemReadIdBits (spec §5.3.4).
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
    // phase, anything else drains word-serially. Under the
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
    // for A/B comparison.
    bool shared_mem_dual_port = true;
    // True: the architectural fixed bank->slot charge (spec §5.7; smem_fixed_mapping_fast_path(),
    // shared_memory_unit.h). False: the bank-conflict-degree charge, A/B only.
    bool shared_mem_fixed_mapping = smem_fixed_mapping_env_default();

    // External memory
    // The fixed backend's read latency in cycles, request to response, and the
    // base of the derived per-channel latencies (mem_channel_latencies()).
    uint32_t external_memory_latency_cycles = 17;
    // Cycles from a write's admission at the single port to its completion, when the
    // wrapper accepts the burst's final beat (spec §5.6.1); independent of read latency.
    uint32_t external_memory_write_complete_cycles = 4;
    uint32_t external_memory_size_bytes = 64 * 1024 * 1024;  // 64 MB

    // External-memory backend selection.
    //   "fixed"    — FixedLatencyMemory (default; used by all unit tests)
    //   "dramsim3" — DRAMSim3Memory backed by the DDR3-800 model
    //   "hbm_f2"   — the F2 HBM path (HbmF2Channel), configured below
    std::string memory_backend = "fixed";
    std::string dramsim3_config_path = "";
    std::string dramsim3_output_dir = "/tmp/dramsim3";
    double      fpga_clock_mhz = 150.0;
    double      dram_clock_mhz = 400.0;             // DDR3-800 I/O = 400 MHz
    // (num_mshrs + copy_engine_max_inflight + write_buffer_depth) x chunks per line, the
    // minimum validate() accepts (spec §5.6); derived so a swept write_buffer_depth carries it.
    uint32_t    dramsim3_request_fifo_depth =
        (num_mshrs + copy_engine_max_inflight + write_buffer_depth) *
        (cache_line_size_bytes / kDefaultDramBytesPerBurst);
    uint32_t    dramsim3_bytes_per_burst = 32;      // BL8 x 32-bit = 32 B
    // Synthetic write-commit latency (DRAM tCK). It does not delay the ack, which
    // DRAMSim3Memory releases at the write's final accepted beat (spec §5.6.1); it only
    // sizes the write-ack queue's capacity bound.
    uint32_t    dramsim3_write_commit_latency_tck = 30;

    // ---- The F2 HBM memory path (memory_backend "hbm_f2") ----------------
    // Spec §5.6.2's simulator mirror (timing/hbm_f2.h): per channel an Avalon->AXI3 bridge
    // with its two clock crossings, then one shared fabric (register slices, HBM IP ports,
    // pseudo-channels as one DRAMSim3 engine). The splitter is built at every SM count.
    // Selecting it sets fpga_clock_mhz 250 and dram_clock_mhz 900 unless either is named
    // (apply_hbm_f2_clock_defaults()).
    //
    // The pseudo-channel model ini (32 x 512 MB, 64-bit, BL 4); default the tree's own file.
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
    // The §5.6.2 slice map. "local", the deployment placement (spec §6.8): SM s's lower-half
    // slices on pseudo-channel hbm_channels_per_sm * s + c, except slice 0 (the runtime
    // image, same on every SM) on the first unowned pseudo-channel, upper halves shared
    // after it; multi-SM requires hbm_ch_sel_lsb == 29. "identity", the reset default:
    // half * channels + c on every SM. "passthrough" (SLICE_REMAP = 0, the Verilated CL
    // core): the AXI address is the SM address zero-extended.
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
    // Abort (std::runtime_error) on a TMEMRD hazard instead of only counting
    // it (Stats::tmemrd_hazard_violations): a TMEMRD reading a row one of its
    // own warp's unretired TMMA/TMEMLD/TMEMZ ops will write. Hardware has no
    // ordering gate on TMEMRD (spec §4.3; ordering is software's TWAIT), so a
    // hit is a kernel bug. JSON "tmemrd_hazard_fatal" or
    // --tmemrd-hazard-fatal=false.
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
