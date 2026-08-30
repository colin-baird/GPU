// prim_ram_sdp — simple-dual-port RAM primitive wrapper (1 write port +
// 1 read port, one clock). The tree's first storage wrapper: at the pinned
// 256x32 configuration it is exactly one Cyclone V M10K block, 100% filled.
//
// This is the storage element every banked structure in the SM is built
// from — TMEM row-parity slices first (spec 7.1), then SMEM banks (5.7),
// GPRF banks, L1 data, IMEM. Contract rule 2: no inferred RAM may appear
// outside rtl/prim/, so those units instantiate this wrapper rather than
// declaring arrays of their own.
//
// Wrapper artifacts (rtl/CLAUDE.md rule 2):
//   1. Behavioral model: this file. The M10K inference template below IS
//      the behavioral model, so artifacts 1 and 2 cannot diverge.
//   2. Quartus mapping: Intel's recommended single-clock simple-dual-port
//      inference template (one clocked process; write with an enable, read
//      through a registered address into a read register, optional second
//      register = the block's own output register), with ramstyle pinning
//      the storage to an M10K rather than MLABs or fabric. The attribute
//      sits on the DECLARATION, never on a statement: the yosys frontend
//      rejects statement attributes (multi-frontend subset rule).
//      Xilinx mapping (Vivado, rtl/CLAUDE.md rule 7): the same template,
//      `ram_style = "block"` beside `ramstyle` pinning it to block RAM
//      (RAMB18/RAMB36); each tool ignores the other's attribute.
//   3. Fit assertion: rtl/synth/probes/ram_sdp/ (job rtl-ram-sdp) pins
//      1 M10K / 0 DSP / setup slack >= 0 for one 256x32 OUTPUT_REG=1
//      instance. SYNTH-PENDING until harvested.
//   4. Semantics: documented below, sourced from the Cyclone V handbook.
//
// ---------------------------------------------------------------------
// Artifact 4 — documented semantics (sourced, not assumed)
//
// Sources (quoted below, section/table numbers as printed):
//   [H] "Embedded Memory Blocks in Cyclone V Devices", CV-52002
//       (2022.07.05), chapter 2 of the Cyclone V Device Handbook Volume 1.
//   [U] "Embedded Memory (RAM: 1-PORT, RAM: 2-PORT, ROM: 1-PORT, and
//       ROM: 2-PORT) User Guide", UG-01068 (2020.03.11).
//
// PORT LIMITS / WIDTH. [H] Table 2-6 gives the M10K's programmable widths
// by depth: depth 256 => "x40 or x32". [H] Table 2-7 (M10K mixed-width
// configurations in SIMPLE DUAL-PORT mode) lists 256x32 and 256x40 as
// legal read/write port configurations; [H] Table 2-8 (TRUE dual-port
// mode) tops out at 512x20 — there is no x32 or x40 column at all. So a
// 256x32 array is one M10K in SDP mode (8,192 of the block's 10,240 bits;
// [H] Table 2-5 "Capacity per block (including parity bits) 10,240"), and
// the wide modes are unavailable to true-dual-port. That asymmetry is
// load-bearing for the SM: a structure needing more than 1R+1W per cycle
// at >x20 width cannot buy ports from the block — it must be banked
// (spec 7.1 TMEM row-parity split).
//
// READ-DURING-WRITE, SAME ADDRESS, ACROSS PORTS = UNDEFINED. [H]
// Table 2-3 lists the M10K's mixed-port RDW output modes as "old data" or
// "don't care"; [U] Table 12 agrees for simple dual-port RAM. [U] section
// 3.5's parameter table pins the IP default:
// read_during_write_mode_mixed_ports — "The default value is DONT_CARE",
// whose meaning is [H] Table 2-3 / [U] 3.12: "The RAM outputs 'don't care'
// or 'unknown' value" (waveform [H] Figure 2-5: "XXXX (unknown data)"),
// and for which "the Intel Quartus Prime software does not analyze the
// timing between write and read operations". [H] closes the section:
// "In the dual-port RAM mode, the mixed-port read-during-write operation
// is supported if the input registers have the same clock. The output
// value during the operation is 'unknown.'"
//   => CONTRACT: `ren && wen && raddr == waddr` in the same cycle yields an
//      UNDEFINED `rdata_q`. Consumers must never rely on it. This is the
//      hardware fact behind spec 7.1's UNPREDICTABLE same-row TMEM
//      read/write case, and it is why "old data" is not promised here even
//      though the block can be configured for it: the timing path is not
//      analyzed under the default, so a collision read is not a value this
//      wrapper can guarantee across fits. The behavioral model below
//      returns OLD data (the natural consequence of the nonblocking
//      template, and ONE of the two modes [H] Table 2-3 permits) — that is
//      a legal choice, not a promise. The stored value is unaffected
//      either way: the write always lands.
//
// POWER-UP STATE = ALL ZEROS. [H] Table 2-4 "Initial Power-Up Values of
// Embedded Memory Blocks": M10K, output registers Used => "Zero
// (cleared)"; Bypassed => "Zero (cleared)". [H] same section: "By default,
// the Intel Quartus Prime software initializes the RAM cells in Cyclone V
// devices to zero unless you specify a .mif", and "Even if a memory is
// pre-initialized (for example, using a .mif), it still powers up with its
// output cleared." Hence: contents zero, `rdata_q` zero, no reset port.
// BRAM contents are not resettable — a parent needing defined contents at
// a point other than power-up re-initializes by writing (spec 6.6's TMEM
// zero sweep is exactly this).
//
// OUTPUT_REG TIMING TABLE. A read is accepted at a rising edge where `ren`
// is high; `rdata_q` presents that location's data after:
//
//   OUTPUT_REG  read latency  M10K structure
//   ----------  ------------  ---------------------------------------
//   0           1 cycle       registered address, output register
//                             bypassed
//   1           2 cycles      registered address + block output
//                             register (the block's own — no fabric FF)
//
// `rdata_q` is updated by exactly one thing: an accepted read, latency
// cycles later. A cycle with `ren` low accepts nothing and therefore causes
// no update — the value holds indefinitely, across writes, across `raddr`
// changes, across everything. Writes are unconditional-latency: a write
// accepted at an edge is visible to every read accepted at a LATER edge.
//
// Verified behaviorally by rtl/tb/prim_ram_sdp/ in both --x-assign 0 and
// --x-assign unique builds at OUTPUT_REG 0 and 1 (contract rule 5: the
// power-up initialization below is what makes the two X modes identical).
//
// OBSERVED MAPPING (harvested fits, 2026-07-30). Standalone (probe P5,
// rtl-ram-sdp): exactly 1 M10K, 0 DSP, slack +3.55 ns — the per-instance
// unit the resource audit multiplies. In context (probe P6, rtl-tensor-mem,
// 64 instances): the fitter packs SAME-CONTROL instances (identical
// addresses and enables) into shared blocks across the x40 width boundary —
// 52 blocks for 64 instances — so in-context counts can undercut the
// per-instance figure; the budget doc records the mechanism. The P6 RAM
// summary also shows the inferred mixed-port read-during-write mode as
// "Old data" (matching this template's behavioral semantics exactly),
// STRONGER than the DONT_CARE default the IP parameter table describes.
// The contract above is unchanged either way: same-address collision reads
// remain UNDEFINED at the wrapper boundary — consumers must not rely on
// the observed old-data behavior surviving a re-fit or a mode change.
module prim_ram_sdp #(
    parameter int WIDTH = 32,
    parameter int DEPTH = 256,
    parameter int OUTPUT_REG = 1   // 1: q registered (2-cycle read), 0: 1-cycle read
) (
    input  logic                     clk,
    // Write port
    input  logic                     wen,
    input  logic [$clog2(DEPTH)-1:0] waddr,
    input  logic [WIDTH-1:0]         wdata,
    // Read port
    input  logic                     ren,
    input  logic [$clog2(DEPTH)-1:0] raddr,
    output logic [WIDTH-1:0]         rdata_q
);

    // Storage. ramstyle steers the fitter to an M10K block (rather than
    // MLABs or registers) and is the whole point of the wrapper existing.
    (* ramstyle = "M10K", ram_style = "block" *)
    logic [WIDTH-1:0] mem_q [DEPTH];

    // Read-data register behind the registered address (M10K read path
    // stage 1; present whether or not the block's output register is used).
    logic [WIDTH-1:0] rd_s1_q;

    // Power-up state, artifact 4: contents and outputs all-zero. `initial`
    // is permitted ONLY inside rtl/prim/ (rtl/CLAUDE.md rule 5: power-up
    // init lives in the wrappers), and it is required here — BRAM has no
    // reset, so this initialization IS the documented power-up value, and
    // it is what makes --x-assign 0 and --x-assign unique agree.
    initial begin
        for (int i = 0; i < DEPTH; i++) begin
            mem_q[i] = '0;
        end
        rd_s1_q = '0;
    end

    // Intel's recommended single-clock SDP inference template: the write
    // and the registered read in one clocked process, no bypass path. The
    // nonblocking read of mem_q is what gives the model old-data on a
    // same-address collision (see artifact 4 — legal, never promised).
    //
    // MULTIDRIVEN waiver: Verilator flags any scalar written by both an
    // initial block and an always_ff. Here that pairing is the mandated
    // power-up-value idiom (rule 5), not two competing drivers — the
    // initial block runs once at time 0 and never again, and there is no
    // reset to fold it into because block RAM has none. Verilator already
    // exempts mem_q (the array form of the same idiom); the exemption just
    // does not extend to the read-path registers.
    /* verilator lint_off MULTIDRIVEN */
    always_ff @(posedge clk) begin
        if (wen) begin
            mem_q[waddr] <= wdata;
        end
        if (ren) begin
            rd_s1_q <= mem_q[raddr];
        end
    end
    /* verilator lint_on MULTIDRIVEN */

    generate
    if (OUTPUT_REG != 0) begin : g_out_reg
        // The block's own output register, enabled by the read request
        // pipelined alongside its data so an accepted read updates rdata_q
        // exactly once and no other cycle updates it at all.
        logic             ren_s1_q;
        logic [WIDTH-1:0] rd_s2_q;

        // Power-up state, artifact 4 (see above).
        initial begin
            ren_s1_q = 1'b0;
            rd_s2_q  = '0;
        end

        // MULTIDRIVEN waiver: power-up-value idiom, see the note above.
        /* verilator lint_off MULTIDRIVEN */
        always_ff @(posedge clk) begin
            ren_s1_q <= ren;
            if (ren_s1_q) begin
                rd_s2_q <= rd_s1_q;
            end
        end
        /* verilator lint_on MULTIDRIVEN */
        assign rdata_q = rd_s2_q;
    end else begin : g_out_bypass
        // Output register bypassed: 1-cycle read.
        assign rdata_q = rd_s1_q;
    end
    endgenerate

endmodule
