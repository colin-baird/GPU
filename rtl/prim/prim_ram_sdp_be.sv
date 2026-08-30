// prim_ram_sdp_be — simple-dual-port RAM primitive wrapper WITH PER-BYTE WRITE
// ENABLES (1 write port + 1 read port, one clock). The byte-enable sibling of
// `prim_ram_sdp`: identical read port, identical power-up and read-latency
// contract, one extra write-side input (`wben`) that masks the write to a
// subset of the word's byte lanes.
//
// Why the tree needs it: the L1 data array composes a lane scatter IN THE
// ARRAY rather than in fabric. A warp store touches an arbitrary subset of the
// bytes of a line, and the alternative — read the line, merge in fabric, write
// it back — costs a read-modify-write turnaround plus a wide byte-wise priority
// merge network (measured at ~6.1 K LE for one direction of the 128-byte line
// port). Byte enables push that merge into the M10K's own write path, where it
// is free. The L1 data array (256 lines x 128 B, 1024-bit extract width)
// instantiates 32 of these as parallel x32b blocks, one per line word.
//
// Contract rule 2: no inferred RAM outside rtl/prim/, so consumers instantiate
// this wrapper rather than declaring byte-enabled arrays of their own. Where a
// consumer needs no masking, it instantiates `prim_ram_sdp` instead — this
// module is not a superset to standardize on, because the byte-enable feature
// carries device constraints (below) the plain wrapper does not.
//
// Wrapper artifacts (rtl/CLAUDE.md rule 2):
//   1. Behavioral model: the flat-row byte-write clocked process below, taken
//      by the simulation, parse and Vivado frontends.
//   2. Quartus mapping: an EXPLICIT `altsyncram` instantiation with
//      `byteena_a`, taken only by the Quartus frontend. See MAPPING RATIONALE
//      immediately below for why this is not an inference template.
//      Xilinx mapping (Vivado, rtl/CLAUDE.md rule 7): the BEHAVIORAL branch
//      -- Vivado defines neither selector macro, so it synthesizes the
//      behavioral text, whose FLAT-ROW byte-write shape is Xilinx's
//      documented byte-write-enable idiom, with `ram_style = "block"` on
//      the storage; one byte-enabled block RAM per instance. The packed
//      byte-lane row Quartus split four ways is rejected by Vivado too, for
//      a different reason: it is not recognized as a RAM at all (see the
//      declaration below).
//   3. Fit assertion: rtl/synth/probes/ram_be/ (job rtl-ram-be) pins
//      1 M10K / 0 DSP / setup slack >= 0 for one 256x32 OUTPUT_REG=1
//      instance — the same shape P5 pins for `prim_ram_sdp`, so the two
//      results subtract: any block-count difference is the price of the byte
//      enables. Re-fit SYNTH-PENDING against the explicit mapping.
//   4. Semantics: documented below, sourced from the Cyclone V handbook and
//      the embedded-memory IP user guides.
//
// ---------------------------------------------------------------------
// MAPPING RATIONALE — why artifacts 1 and 2 are now SEPARATE TEXTS
//
// The first version of this wrapper used Intel's byte-enabled RAM INFERENCE
// template (storage as an array of packed byte lanes, written lane by lane
// under `wben`), so that one text served as both the behavioral model and the
// Quartus mapping and the two could not diverge. Probe P16 REFUTED that route
// on the target toolchain: Quartus Prime Lite 24.1std at 256x32 produced
// **4 M10K, not 1**. The map stage decomposed the per-lane write loop into
// four INDEPENDENT 256x8 `DUAL_PORT` altsyncrams, one per byte lane
// (`run.log` Info 276029 x4, each WIDTH_A=8 / NUMWORDS=256), instead of one
// 256x32 block with `byteena_a`. Functionally correct, physically 4x: at the
// L1 data array's 32 instances that idiom costs 128 M10K against a 32-block
// budget row. The explicit instantiation below is the pre-declared fallback,
// adopted by user decision.
//
// THE COST OF THE REMAP, STATED PLAINLY: artifacts 1 and 2 are no longer the
// same text, so they CAN diverge, and a divergence between them is rule 2's
// highest-severity bug class — it would silently invalidate every result the
// Verilated model produces for every consumer of this wrapper. Nothing in the
// per-commit gates can see the Quartus branch (Verilator and yosys both take
// the model), so the discipline is: the contract points below are stated ONCE,
// the behavioral model is written to them, and the altsyncram parameters are
// chosen to match them clause by clause. The directed TB
// (rtl/tb/prim_ram_sdp_be/) pins the model against exactly those clauses:
//
//   contract point        model                     altsyncram parameter
//   --------------------  ------------------------  -----------------------
//   read latency 1 or 2   rd_s1_q / rd_s2_q         address_reg_b CLOCK0 +
//   by OUTPUT_REG                                   outdata_reg_b
//                                                   CLOCK0/UNREGISTERED
//   rdata_q holds while   update gated by ren /     rden_b (read enable
//   ren is low            ren_s1_q                  retains the last read
//                                                   value — [A] p.15)
//   byte masking          per-lane write under      byteena_a +
//                         wben                      width_byteena_a,
//                                                   byte_size 8
//   power-up all zeros    initial block             no init_file +
//                                                   power_up_uninitialized
//                                                   FALSE ([A] Table 17)
//   same-address RDW      (untested — undefined)    read_during_write_mode_
//   undefined                                       mixed_ports DONT_CARE
//
// Only artifact 3 — the fit — can check the Quartus half, which is why the
// probe is a gate on this wrapper and not a nice-to-have.
//
// FRONTEND SELECTION. One `ifdef`, resolved to `PRIM_RAM_SDP_BE_QUARTUS`:
// Quartus Prime Lite 24.1std predefines `ALTERA_RESERVED_QIS` during
// synthesis (the macro its own generated IP tests with `ifndef` to drop
// simulation-only directives), and the probe project ALSO sets
// `PRIM_RAM_SDP_BE_ALTSYNCRAM` explicitly via `VERILOG_MACRO` — either one
// selects the altsyncram branch, so the mapping does not hinge on an implicit
// tool macro being defined for `.sv` inputs. Verilator and yosys define
// neither and take the model with no flags in either gate. The tree's macro
// ban (rtl_coding_standard.md § No flop macros) exempts `ifdef` guards for
// tool workarounds that name the tool and version; the selector define is
// `undef`'d at the end of this file so nothing leaks into a single-unit
// compilation. If a future Quartus project takes the model branch by mistake,
// the failure is loud and pre-diagnosed: block count x4 with Info 276029 per
// byte lane.
//
// ---------------------------------------------------------------------
// Artifact 4 — documented semantics (sourced, not assumed)
//
// Sources (quoted below, section/table numbers as printed):
//   [H] "Embedded Memory Blocks in Cyclone V Devices", CV-52002
//       (2022.07.05), chapter 2 of the Cyclone V Device Handbook Volume 1.
//   [U] "Embedded Memory (RAM: 1-PORT, RAM: 2-PORT, ROM: 1-PORT, and
//       ROM: 2-PORT) User Guide", UG-01068 (2020.03.11).
//   [A] "Internal Memory (RAM and ROM) User Guide", UG-01068 (November 2009
//       edition) — the revision that still documents the ALTSYNCRAM
//       megafunction's own port and parameter tables (Tables 16 and 17),
//       which is the mapping instantiated below.
//
// Everything `prim_ram_sdp`'s artifact 4 states about PORT LIMITS/WIDTH,
// MIXED-PORT READ-DURING-WRITE, POWER-UP STATE and the OUTPUT_REG TIMING
// TABLE holds here unchanged; this section documents only what the byte
// enables add or constrain.
//
// BYTE-ENABLE GRANULARITY = 8 DATA BITS, PINNED. [H] "Byte Enable in Embedded
// Memory Blocks": "The byte enable controls mask the input data so that only
// specific bytes of data are written. The unwritten bytes retain the values
// written previously", "The MSB and LSB of the byteena signal correspond to
// the MSB and LSB of the data bus, respectively", and "The byte enables are
// active high". The granularity is a CONFIGURED value, not a fixed one: [U]
// section 3.9 gives the legal byte sizes as "5, 8, 9, and 10, depending on the
// type of embedded memory blocks. The values of 5 and 10 are only supported by
// MLAB", and requires that "the width of the data input port must be a
// multiple of the size of a byte for the byte-enable port". So on an M10K the
// unambiguously legal sizes are 8 and 9 (9 being the parity-carrying byte),
// and this wrapper PINS 8 — see AMBIGUITY 1 below for why it does not offer
// the choice. A 32-bit word therefore takes a 4-bit `wben`, `wben[i]` guarding
// `wdata[i*8 +: 8]`.
//   The device tables tabulate only the widest modes — [H] Table 2-12
// "byteena Controls in x20 Data Width" (2 bits, 10 data bits each) and
// Table 2-13 "byteena Controls in x40 Data Width" (4 bits, 10 bits each) —
// because those are the modes where a lane spans 8 data + 2 parity bits:
// "If you are using parity bits, on the M10K blocks, the byte enable function
// controls 8 data bits and 2 parity bits". In the non-parity x32 mode used
// here, a lane is 8 data bits and the mapping is the plain one.
//
// SAME-ADDRESS READ-DURING-WRITE = UNDEFINED, MASKED LANES INCLUDED. The
// wrapper is a SIMPLE dual-port RAM, so a collision between its two ports is a
// MIXED-port read-during-write, which [H] Table 2-3 and [U] Table 12 already
// leave as "old data" or "don't care" with DONT_CARE the IP default — the
// contract `prim_ram_sdp` states, and it is unchanged here: `ren && wen &&
// raddr == waddr` yields an UNDEFINED `rdata_q`, whole word, whether or not
// the colliding lanes were masked. The byte-enable-specific corner in the
// documentation is a SAME-port question and does not reach this wrapper:
// [U] Table 12 footnotes (12)/(14) offer "NEW_DATA_WITH_NBE_READ for old data
// on masked byte" and "NEW_DATA_NO_NBE_READ for x on masked byte" only for
// same-port RDW, and footnote (8) states "Simple dual-port RAM only supports
// mixed-port RDW". [H] "Data Byte Output" gives the device-level answer for
// the write port's own output: "In M10K blocks, the corresponding masked data
// byte output appears as a 'don't care' value" — a masked lane's read-back on
// the WRITING port is don't-care on M10K, and "the 'current data' value is not
// supported" there (unlike MLABs). None of this weakens or strengthens the
// mixed-port contract above; it is why the contract is not narrowed.
//   => CONTRACT: identical to `prim_ram_sdp` — a same-address collision read
//      is UNDEFINED. What IS promised, and what the TB checks, is the STORED
//      state: enabled lanes take `wdata`, masked lanes retain their previous
//      value, and both are visible to every read accepted at a later edge.
//
// WRITE ENABLE vs BYTE ENABLE. [H]: "The write enable (wren) signal, together
// with the byte enable (byteena) signal, control the write operations on the
// RAM blocks. By default, the byteena signal is high (enabled) and only the
// wren signal controls the writing." `wen` gates the whole write; `wben` then
// selects lanes within it. `wen && wben == '0` writes nothing — a legal,
// fully-defined no-op, not a corner.
//
// BYTE ENABLES AND THE OUTPUT REGISTER. No documented constraint. The
// byte-enable text in both sources is written entirely in terms of the WRITE
// port (data mask, write-enable interaction, byte registers), while
// `OUTPUT_REG` selects the READ port's output register — orthogonal
// structures. The constraints [U] does place on `byteena_a` are unrelated to
// output registers: it is unsupported "If implement_in_les parameter is set to
// ON" and "If operation_mode parameter is set to ROM", and (in the
// ALTSYNCRAM 2-PORT form) "not supported when use_eab parameter is set to
// OFF" — i.e. byte enables require real block RAM, which is what
// `ram_block_type("M10K")` forces here. Absence of a stated constraint is not
// a positive guarantee, so this was a fit question, and both answers are now
// in: probe P16 pins OUTPUT_REG=1 and probe P18 pins OUTPUT_REG=0 at the same
// 256x32 geometry, one M10K per instance either way (see AMBIGUITY 2).
//
// READ ENABLE = HOLD. The `rdata_q`-holds-while-`ren`-is-low clause is the one
// contract point the explicit mapping buys from a PORT rather than from a
// template, so it is sourced directly. [A] "Read Enable" (p.15): "If you
// create the read-enable port and perform a write operation (with the read
// enable port deasserted), the data output port retains the previous values
// that are held during the most recent active read enable." That is exactly
// the model's rule — an accepted read is the only thing that moves `rdata_q`,
// at the OUTPUT_REG latency, and nothing else moves it ever. [A] Table 8
// tabulates read-enable support for simple dual-port RAM on "Cyclone III,
// Arria II GX, and newer Devices" by block type, listing M9K/M144K — that
// revision predates the M10K, so M10K support is read across from the M9K row
// (see AMBIGUITY 3), corroborated by the harvested P5/P6 fits, where the
// inference route's `ren` became the block's own read enable at 1 M10K.
//
// POWER-UP STATE = ALL ZEROS, under the explicit mapping too. [A] Table 17,
// `init_file`: "If omitted, the default value for all contents is 0. If you
// want to initialize the content to x on power-up simulation, refer to
// power_up_uninitialized parameter", and `power_up_uninitialized` is the
// parameter "to specify whether to initialize memory content data to X on
// power-up simulation" — set FALSE below, with no `init_file`, which is the
// same all-zero power-up [H] Table 2-4 states for the device ("Zero
// (cleared)" for M10K output registers whether used or bypassed). The
// behavioral model's `initial` block reproduces it, so the two halves agree
// and the two X-assign modes agree with each other.
//
// WIDTH CONSTRAINT. `WIDTH` must be a multiple of 8 ([U] 3.9's divisibility
// rule, at the pinned byte size) AND a legal M10K simple-dual-port port width
// ([H] Tables 2-6/2-7). The first is checked at elaboration below; the second
// cannot be, and is the fit's job. Note that the two interact: x40 and x20 are
// legal M10K SDP widths but are NOT multiples of 8, so the parity-carrying
// wide modes are unreachable through this wrapper by construction — a
// byte-enabled structure pays for its masking in usable block width. The
// shipped shape is 256x32 (8,192 of the block's 10,240 bits).
//
// AMBIGUITY 1 (documented, not resolved): the two sources disagree on whether
// byte size 10 is legal on an M10K. [U] 3.9 says "The values of 5 and 10 are
// only supported by MLAB", while [U]'s own parameter-settings table for "What
// is the width of a byte for byte enables?" lists "M10K and M20K: 8, 9, or
// 10" — and [H] Table 2-13's x40 mapping (four lanes of 10 bits) reads like
// the second. The resolution matters only to a would-be x40/x20 parity-mode
// consumer; this wrapper sidesteps it by pinning byte size 8, where both
// sources agree, and by rejecting non-multiple-of-8 widths at elaboration. If
// a future structure wants the x40 mode's density with masking, the ambiguity
// must be resolved by a fit, not by reading — flag it, do not pick.
//
// AMBIGUITY 2 (RESOLVED BY FIT, not by documentation): no source consulted
// states whether byte enables are available with the output register bypassed
// — the silence is consistent with "orthogonal, hence unremarkable", but it is
// silence. The P18 fit (`rtl-l1-data-array`, 32 instances of 256x32 at
// OUTPUT_REG=0) answers it physically: exactly 1 M10K per instance, no
// per-byte decomposition and no repacking, so `byteena_a` and the bypassed
// output register compose. The documentation gap itself remains — a future
// geometry outside 256x32/byte-size-8 re-opens the question and takes its own
// fit, not a read-across from this one.
//
// AMBIGUITY 3 (documented, not resolved): no consulted revision tabulates
// read-enable support for the M10K specifically — [A]'s Table 8 predates the
// block and names M9K/M144K, and the Cyclone V handbook [H] describes the read
// enable without a per-mode support matrix. The clause is therefore read
// across from the M9K row and corroborated by fits rather than by a statement
// about M10K. It matters because the hold rule is a contract point consumers
// rely on; a Quartus warning that `rden_b` is unsupported for this block would
// be the signal to re-derive it, and the P16 re-fit is where that surfaces.
//
// The behavioral model is verified by rtl/tb/prim_ram_sdp_be/ in both
// --x-assign 0 and --x-assign unique builds at OUTPUT_REG 0 and 1 (contract
// rule 5: the power-up initialization below is what makes the two X modes
// identical). The altsyncram mapping is verified only by the fit — see
// MAPPING RATIONALE.
// Frontend selector (see MAPPING RATIONALE). Either trigger selects the
// Quartus branch: `ALTERA_RESERVED_QIS` is predefined by Quartus Prime Lite
// 24.1std during synthesis, and `PRIM_RAM_SDP_BE_ALTSYNCRAM` is set explicitly
// by the project (`VERILOG_MACRO`) so the mapping does not depend on the
// implicit macro alone. The `elsif` chain means the selector is defined at most
// once even when both triggers are present, and it is `undef`'d at the end of
// the file so nothing leaks into a single-unit compilation.
`ifdef ALTERA_RESERVED_QIS
`define PRIM_RAM_SDP_BE_QUARTUS
`elsif PRIM_RAM_SDP_BE_ALTSYNCRAM
`define PRIM_RAM_SDP_BE_QUARTUS
`endif

module prim_ram_sdp_be #(
    parameter int WIDTH = 32,      // must be a multiple of 8 (see artifact 4)
    parameter int DEPTH = 256,
    parameter int OUTPUT_REG = 1   // 1: q registered (2-cycle read), 0: 1-cycle read
) (
    input  logic                     clk,
    // Write port. wben is active-high, LSB = low byte lane of wdata; a lane
    // whose bit is low retains its stored value. wen gates the whole write.
    input  logic                     wen,
    input  logic [WIDTH/8-1:0]       wben,
    input  logic [$clog2(DEPTH)-1:0] waddr,
    input  logic [WIDTH-1:0]         wdata,
    // Read port
    input  logic                     ren,
    input  logic [$clog2(DEPTH)-1:0] raddr,
    output logic [WIDTH-1:0]         rdata_q
);

    // Byte size pinned to 8 (artifact 4, AMBIGUITY 1) and the lane count it
    // implies. Both are localparams, not parameters: the granularity is a
    // device-semantics decision of this wrapper, not a knob for consumers.
    localparam int BYTE_W = 8;
    localparam int LANES  = WIDTH / BYTE_W;

    // Elaboration guard for [U] 3.9's divisibility rule. Instancing a module
    // that does not exist is the tree's static-assert idiom (see
    // tensor_smem_cluster.sv): an elaboration $error is rejected outright by
    // the Quartus frontend even when the guard holds, while a missing module
    // is legal in all frontends when the branch is not taken and fatal in both
    // authorities when it is.
    generate
    if (WIDTH % BYTE_W != 0) begin : g_width_guard
        prim_ram_sdp_be_width_must_be_a_multiple_of_eight u_static_assert ();
    end
    endgenerate

`ifdef PRIM_RAM_SDP_BE_QUARTUS
    localparam int ADDR_W = $clog2(DEPTH);

    // ------------------------------------------------------------------
    // Artifact 2 — the Quartus mapping. Explicit `altsyncram` with
    // `byteena_a`, because the inference route measured 4 M10K at this shape
    // (MAPPING RATIONALE). Every parameter below is the encoding of one
    // contract clause; the behavioral model in the `else` branch is written
    // to the same clauses, and only the fit can check that they agree.
    //
    // Port B is read-only (`operation_mode` DUAL_PORT), so `wren_b` /
    // `data_b` / `byteena_b` are tied off and `q_a` is unused — the tie-off
    // set Quartus's own generated 2-PORT code carries.
    //
    // The two arms differ ONLY in `outdata_reg_b`. They are written out
    // rather than folded into a ternary because a string parameter selected
    // by `?:` is zero-padded to the wider operand, and whether the Quartus
    // frontend then still matches it against `"CLOCK0"` is not something any
    // local gate can check — the one place in this file where duplication is
    // cheaper than an untestable assumption.
    generate
    if (OUTPUT_REG != 0) begin : g_alt_out_reg
        altsyncram #(
            .address_aclr_b                    ("NONE"),
            .address_reg_b                     ("CLOCK0"),
            .byte_size                         (BYTE_W),
            .clock_enable_input_a              ("BYPASS"),
            .clock_enable_input_b              ("BYPASS"),
            .clock_enable_output_b             ("BYPASS"),
            .intended_device_family            ("Cyclone V"),
            .lpm_type                          ("altsyncram"),
            .numwords_a                        (DEPTH),
            .numwords_b                        (DEPTH),
            .operation_mode                    ("DUAL_PORT"),
            .outdata_aclr_b                    ("NONE"),
            .outdata_reg_b                     ("CLOCK0"),
            .power_up_uninitialized            ("FALSE"),
            .ram_block_type                    ("M10K"),
            // Required whenever rden_b is connected: the parameter defaults
            // to CLOCK1, which demands a second clock this single-clock
            // wrapper does not have (Quartus 24.1std error 272006). CLOCK0
            // clocks the read enable with the read address, matching the
            // model's `if (ren)` on the same edge — and matching what the
            // refuted inference route reported (RDCONTROL_REG_B = CLOCK0).
            .rdcontrol_reg_b                   ("CLOCK0"),
            .read_during_write_mode_mixed_ports("DONT_CARE"),
            .width_a                           (WIDTH),
            .width_b                           (WIDTH),
            .width_byteena_a                   (LANES),
            .widthad_a                         (ADDR_W),
            .widthad_b                         (ADDR_W)
        ) u_altsyncram (
            .address_a     (waddr),
            .address_b     (raddr),
            .byteena_a     (wben),
            .clock0        (clk),
            .data_a        (wdata),
            .rden_b        (ren),
            .wren_a        (wen),
            .q_b           (rdata_q),
            .aclr0         (1'b0),
            .aclr1         (1'b0),
            .addressstall_a(1'b0),
            .addressstall_b(1'b0),
            .byteena_b     (1'b1),
            .clock1        (1'b1),
            .clocken0      (1'b1),
            .clocken1      (1'b1),
            .clocken2      (1'b1),
            .clocken3      (1'b1),
            .data_b        ({WIDTH{1'b1}}),
            .eccstatus     (),
            .q_a           (),
            .rden_a        (1'b1),
            .wren_b        (1'b0)
        );
    end else begin : g_alt_out_bypass
        altsyncram #(
            .address_aclr_b                    ("NONE"),
            .address_reg_b                     ("CLOCK0"),
            .byte_size                         (BYTE_W),
            .clock_enable_input_a              ("BYPASS"),
            .clock_enable_input_b              ("BYPASS"),
            .clock_enable_output_b             ("BYPASS"),
            .intended_device_family            ("Cyclone V"),
            .lpm_type                          ("altsyncram"),
            .numwords_a                        (DEPTH),
            .numwords_b                        (DEPTH),
            .operation_mode                    ("DUAL_PORT"),
            .outdata_aclr_b                    ("NONE"),
            .outdata_reg_b                     ("UNREGISTERED"),
            .power_up_uninitialized            ("FALSE"),
            .ram_block_type                    ("M10K"),
            // Required whenever rden_b is connected: the parameter defaults
            // to CLOCK1, which demands a second clock this single-clock
            // wrapper does not have (Quartus 24.1std error 272006). CLOCK0
            // clocks the read enable with the read address, matching the
            // model's `if (ren)` on the same edge — and matching what the
            // refuted inference route reported (RDCONTROL_REG_B = CLOCK0).
            .rdcontrol_reg_b                   ("CLOCK0"),
            .read_during_write_mode_mixed_ports("DONT_CARE"),
            .width_a                           (WIDTH),
            .width_b                           (WIDTH),
            .width_byteena_a                   (LANES),
            .widthad_a                         (ADDR_W),
            .widthad_b                         (ADDR_W)
        ) u_altsyncram (
            .address_a     (waddr),
            .address_b     (raddr),
            .byteena_a     (wben),
            .clock0        (clk),
            .data_a        (wdata),
            .rden_b        (ren),
            .wren_a        (wen),
            .q_b           (rdata_q),
            .aclr0         (1'b0),
            .aclr1         (1'b0),
            .addressstall_a(1'b0),
            .addressstall_b(1'b0),
            .byteena_b     (1'b1),
            .clock1        (1'b1),
            .clocken0      (1'b1),
            .clocken1      (1'b1),
            .clocken2      (1'b1),
            .clocken3      (1'b1),
            .data_b        ({WIDTH{1'b1}}),
            .eccstatus     (),
            .q_a           (),
            .rden_a        (1'b1),
            .wren_b        (1'b0)
        );
    end
    endgenerate
`else
    // ------------------------------------------------------------------
    // Artifact 1 — the behavioral model, and the XILINX MAPPING (rtl/CLAUDE.md
    // rule 7): Vivado defines neither selector macro, so this is the branch
    // it synthesizes. Storage is an array of FLAT WIDTH-bit rows, written
    // one byte lane at a time under `wben` through a part-select — Xilinx's
    // documented byte-write-enable idiom, which Vivado maps to one
    // byte-enabled block RAM per instance. The shape is load-bearing for
    // that mapping: a packed two-dimensional row (`[LANES-1:0][BYTE_W-1:0]`)
    // reads identically but is NOT inferred as a RAM by Vivado ("incorrect
    // usage", the `ram_style` attribute ignored under Synth 8-7186), which
    // leaves the whole array in flops. Under Quartus this branch is not
    // compiled at all (the fitter splits the byte-lane template four ways;
    // MAPPING RATIONALE), so the `ramstyle` attribute is absent here and
    // only the Vivado one is present.
    (* ram_style = "block" *)
    logic [WIDTH-1:0] mem_q [DEPTH];

    // Read-data register behind the registered address (M10K read path
    // stage 1; present whether or not the block's output register is used).
    logic [WIDTH-1:0] rd_s1_q;

    // Power-up state, artifact 4: contents and outputs all-zero — the same
    // state `power_up_uninitialized("FALSE")` with no `init_file` gives the
    // real block. `initial` is permitted ONLY inside rtl/prim/
    // (rtl/CLAUDE.md rule 5: power-up init lives in the wrappers), and it is
    // required here — BRAM has no reset, so this initialization IS the
    // documented power-up value, and it is what makes --x-assign 0 and
    // --x-assign unique agree.
    initial begin
        for (int i = 0; i < DEPTH; i++) begin
            mem_q[i] = '0;
        end
        rd_s1_q = '0;
    end

    // The lane-masked write and the registered read in one clocked process,
    // no bypass path. The nonblocking read of mem_q is what gives the model
    // old-data on a same-address collision (see artifact 4 — legal, never
    // promised, and mapped to `read_during_write_mode_mixed_ports`
    // "DONT_CARE" on the Quartus side).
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
        for (int unsigned b = 0; b < LANES; b++) begin
            if (wen && wben[b]) begin
                mem_q[waddr][b*BYTE_W +: BYTE_W] <= wdata[b*BYTE_W +: BYTE_W];
            end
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
        // exactly once and no other cycle updates it at all — the model of
        // `rden_b`'s documented hold ([A] p.15).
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
`endif

endmodule

// Selector scope ends with the file (see MAPPING RATIONALE).
`ifdef PRIM_RAM_SDP_BE_QUARTUS
`undef PRIM_RAM_SDP_BE_QUARTUS
`endif
