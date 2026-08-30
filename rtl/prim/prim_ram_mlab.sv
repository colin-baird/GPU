// prim_ram_mlab — simple-dual-port LUTRAM primitive wrapper with an
// ASYNCHRONOUS (unregistered) read port, mapped to Cyclone V MLABs. One
// synchronous write port, one combinational read port, one clock, no read
// enable.
//
// Why the tree needs it: the M10K wrappers price a word by its WIDTH, not by
// its capacity — the block's widest simple-dual-port mode is x40, so a
// 1,300-bit record costs ceil(1300/40) = 33 blocks whatever the depth, and a
// 4-entry file of such records burns 33 blocks to hold 1.3% of them. The MLAB
// is the opposite shape: 32 x 20 bits of LUTRAM per block ([H] "Types of
// Embedded Memory"), so the same 4 x 1,300 file costs ceil(1300/20) = 65 MLABs
// and no M10K at all — and MLABs come out of the LAB pool, which the memory
// system is not short of. The wide-shallow flop structures this replaces are
// the SM's largest recoverable ALM line items.
//
// The read port being ASYNCHRONOUS is the whole reason this is a separate
// wrapper rather than a `prim_ram_sdp` parameterization. A consumer that
// registers the read address and then reads a block RAM pays a cycle; a
// consumer with a registered index that needs the record THIS cycle (a FIFO
// head, an entry-read port whose output register already exists downstream)
// pays none. That is what makes a flops-to-LUTRAM conversion schedule-free,
// and it is only available on the MLAB: [A] p.11 states that "Stratix III and
// newer devices support asynchronous read memory for simple dual-port RAM mode
// if you choose MLAB memory block with unregistered rdaddress port".
//
// Contract rule 2: no inferred RAM outside rtl/prim/, so consumers instantiate
// this wrapper rather than declaring wide-shallow arrays of their own. Where a
// consumer can afford a registered read, it instantiates `prim_ram_sdp`
// instead — this module is not the one to standardize on, because the
// asynchronous read carries an input contract (below) the synchronous
// wrappers do not.
//
// Wrapper artifacts (rtl/CLAUDE.md rule 2):
//   1. Behavioral model: the array + clocked write + continuous read below.
//   2. Quartus mapping: the SAME text — Intel's MLAB inference template, the
//      storage pinned by `ramstyle`. See MAPPING RATIONALE for why this is an
//      inference template and what the pre-declared fallback is.
//      Xilinx mapping (Vivado, rtl/CLAUDE.md rule 7): the same template,
//      `ram_style = "distributed"` beside `ramstyle` pinning it to LUTRAM
//      -- the CLB-memory analogue of the MLAB, asynchronous-read like it.
//   3. Fit assertion: rtl/synth/probes/ram_mlab/ (probe P28, job rtl-ram-mlab)
//      pins MLAB count == 32 / M10K == 0 / DSP == 0 / setup slack >= 0 for one
//      640 x 4 instance — the consumer-like wide-shallow shape, where
//      ceil(640/20) = 32 makes any fragmentation unmistakable. HARVESTED
//      2026-08-09, all assertions pass; see OBSERVED MAPPING at the end of
//      this header.
//   4. Semantics: documented below, sourced from the Cyclone V handbook and
//      the Altera internal-memory user guide.
//
// ---------------------------------------------------------------------
// MAPPING RATIONALE — one text, and the fallback if it stops being one
//
// Artifacts 1 and 2 are the same text here, which is the preferred state: they
// cannot diverge, and rule 2's highest-severity bug class (a behavioral model
// that does not reproduce the real primitive) is structurally impossible for
// everything the template itself expresses. `prim_ram_sdp` is in the same
// state; `prim_ram_sdp_be` is not, because probe P16 caught Quartus Prime Lite
// 24.1std refusing the byte-enable inference template and fragmenting a
// 256x32 block four ways. The same class of risk applies to this template and
// is the reason probe P28 exists as a GATE rather than a nice-to-have: an
// inference template is a request, and only a fit report says whether the
// fitter honored it.
//
// The two ways this request can be refused, and their signatures in the fit:
//   * FRAGMENTATION into registers. Quartus does not infer memory blocks for
//     very small arrays by default, and a 4-deep array is very small. The
//     `ramstyle` attribute is the explicit override; if it is not honored the
//     storage lands in fabric flops — memory-LAB count 0, ALM count several
//     times the memory-only figure, and P28's `mlab` assertion fails.
//   * DISPLACEMENT into an M10K. A fitter free to choose would rather spend
//     one block than 32 LABs; `ramstyle` is what forbids it, and P28's
//     `m10k == 0` is what checks that the prohibition held.
//
// PRE-DECLARED FALLBACK (not taken; recorded so the next round is a decision
// and not a search). Altera's own guidance for this exact structure is an
// explicit `altdpram` instantiation: [A] p.28 "Use ALTDPRAM megafunction if
// you want to create a asynchronous read dual-port RAM support", and [A]
// Table 19's `ram_block_type` entry gives the parameter set verbatim — "Set
// the following parameters if you want to create an asynchronous read RAM:
// ram_block_type = MLAB, rdaddress_reg = UNREGISTERED, rdcontrol_reg =
// UNREGISTERED, outdata_reg = UNREGISTERED", with `indata_reg` /
// `wraddress_reg` / `wrcontrol_reg` = INCLOCK (Table 19: "For Stratix, Stratix
// GX, Cyclone, and newer devices, the legal value is only INCLOCK"), `width` /
// `widthad` / `numwords` from the parameters, and no `lpm_file` ("If omitted,
// the default value for all contents is 0"). Adopting it would split artifacts
// 1 and 2 into two texts and buy `prim_ram_sdp_be`'s ifdef-selected-frontend
// discipline along with the divergence risk it carries — a cost to pay only
// against a fit that refuses the template.
//
// `no_rw_check` IS A CONTRACT CLAUSE, NOT A HINT. The attribute below reads
// `ramstyle = "MLAB, no_rw_check"`. The second value tells the fitter not to
// preserve this HDL's read-during-write behavior, and it is REQUIRED for
// correctness of the mapping rather than merely helpful: the model's
// continuous read of a nonblocking-written array shows OLD data during a
// same-address write cycle, and an unregistered-output MLAB CANNOT produce old
// data ([H] Table 2-3 — for MLAB the "old data" and "new data" modes are
// "available only if the output is registered"). Asked to honor the HDL
// literally the fitter must either add bypass logic in fabric or reject the
// MLAB; `no_rw_check` says what artifact 4 already says — the collision value
// is undefined and no consumer may read it.
//
// ---------------------------------------------------------------------
// Artifact 4 — documented semantics (sourced, not assumed)
//
// Sources (quoted below, section/table numbers as printed):
//   [H] "Embedded Memory Blocks in Cyclone V Devices", CV-52002, chapter 2 of
//       the Cyclone V Device Handbook Volume 1, plus chapter 1 "Logic Array
//       Blocks and Adaptive Logic Modules in Cyclone V Devices" for the MLAB's
//       geometry.
//   [A] "Internal Memory (RAM and ROM) User Guide", UG-01068 (November 2009
//       edition) — the revision that still documents the ALTDPRAM
//       megafunction's port and parameter tables (Tables 18 and 19) and the
//       TriMatrix-era MLAB behavior tables (Tables 2, 8, 9 and 10).
//
// GEOMETRY AND BLOCK COUNT. [H] chapter 1: "Each MLAB supports a maximum of
// 640 bits of simple dual-port SRAM. You can configure each ALM in an MLAB as
// a 32 x 2 memory block, resulting in a configuration of 32 x 20 simple
// dual-port SRAM block per MLAB", and [H] Table 2-5 gives MLAB "Total RAM bits
// (including parity bits) 640". An MLAB is a LAB — ten ALMs — spent as memory,
// so its cost is an ALM cost, not a block cost, and it is bounded: [H]'s
// device tables and the fitter's own report both cap memory LABs at "up to
// half of total LABs".
//   => COST RULE: an instance costs ceil(WIDTH/20) x ceil(DEPTH/32) MLABs =
//      10 x that many ALMs, and ZERO M10K. Width is the binding term at every
//      shape this wrapper exists for; the depth term is 1 for all DEPTH <= 32.
//      Only DEPTH <= 32 is fit-confirmed — a deeper instance adds a read mux
//      across the depth slices that no probe has priced.
//
// MODE. [H] Table 2-9 lists Simple dual-port RAM as supported on the MLAB:
// "You can simultaneously perform one read and one write operations to
// different locations where the write operation happens on port A and the read
// operation happens on port B." True dual-port is NOT available on an MLAB
// (same table, and [A] Table 9: "MLAB is not supported in tdp RAM"), so a
// consumer needing a second read port replicates the bank — which is cheap
// here in a way it never is on an M10K, because the cost is linear in LABs.
//
// WRITE = SYNCHRONOUS, RISING EDGE, GATED BY `wen`. [H] Table 2-5
// "Write/read operation triggering": MLAB "Rising clock edges". [H]'s
// Embedded Memory Modes caution applies to this mode: "To avoid corrupting the
// memory contents, do not violate the setup or hold time on any of the memory
// block input registers during read or write operations." A write accepted at
// an edge is visible to every read of that address from after that edge
// onward. See AMBIGUITY 1 for the older source's disagreement about which edge
// the MLAB uses internally, and why it does not change this clause.
//
// READ = ASYNCHRONOUS, COMBINATIONAL, NO READ ENABLE. [A] p.11: "Stratix III
// and newer devices support asynchronous read memory for simple dual-port RAM
// mode if you choose MLAB memory block with unregistered rdaddress port".
// [H] Table 2-5 "Asynchronous memory": M10K "—", MLAB "Only for flow-through
// read memory operations." [H]'s design guideline explains where the register
// that is being left out lives: "Because of the dual-purpose architecture of
// the MLAB, only data input and output registers are available in the block.
// The MLABs gain read address registers from the ALMs" — i.e. the read address
// register is an ordinary ALM flop OUTSIDE the array, so omitting it is a
// legal configuration rather than a bypass of something internal.
//   There is no read enable, and this is not an omission: [A] Table 8
// "Read-Enable Support in Different Device Families" marks the MLAB column "X"
// (unsupported) for simple dual-port RAM, and [A] Table 18 says of ALTDPRAM's
// `rden` port that it "is not supported when the ram_block_type parameter is
// set to MLAB". `rdata` therefore has no hold behavior to specify: it is a
// function of `raddr` and the array contents, and of nothing else.
//   => TIMING-MODEL CONSEQUENCE, STATED PLAINLY: `rdata` is a COMBINATIONAL
//      output — forward data leaving a module unregistered, which
//      timing_discipline.md forbids for ordinary stage boundaries and which is
//      exactly what this primitive sells. It is not a pipeline stage and it
//      adds no cycle. In the consumer's cycle it is a combinational element in
//      series with whatever drives `raddr` and whatever consumes `rdata`: a
//      registered index in, a flop or a further combinational cone out. A
//      consumer classifies the LOOKUP, not the wrapper, and the boundary it
//      publishes to the rest of the design is its own register — the same
//      shape as reading a flop array through a mux, which is what this
//      wrapper is replacing and why the conversions are schedule-free. The
//      port carries no `_q` suffix precisely so that this is visible in every
//      instantiation (rtl_coding_standard.md § Cross-module interfaces).
//
// SAME-ADDRESS READ-DURING-WRITE = UNDEFINED, AND AN INPUT CONTRACT. A
// collision between this wrapper's two ports is a MIXED-port read-during-write
// ([A] Table 9 note (2): "Simple dual-port RAM only supports mixed-port RDW").
// [H] Table 2-3 enumerates the MLAB's mixed-port output modes and gates two of
// the four on a register this wrapper does not have: "new data" — "This mode
// is available only if the output is registered"; "old data" — "For MLAB, this
// mode is available only if the output is registered". What remains for an
// UNREGISTERED output is "don't care" and "constrained don't care", both of
// which [H] describes as "The RAM outputs 'don't care' or 'unknown' value"
// (waveform [H] Figure 2-5: "XXXX (unknown data)"), and [H] closes the section
// with "In the dual-port RAM mode, the mixed-port read-during-write operation
// is supported if the input registers have the same clock. The output value
// during the operation is 'unknown.'"
//   The MLAB's own row goes further than an unknown value. [H] Table 2-3's
// "don't care" entry says that "For MLAB, the Quartus II software analyzes the
// timing between write and read operations by default", and names the option
// that disables that analysis: "Do not analyze the timing between write and
// read operation. Metastability issues are prevented by never writing and
// reading at the same address at the same time". The hazard the tool is
// analyzing for is a METASTABILITY hazard, not a stale-value one — a
// combinational read of a cell being written is a read of a cell in
// transition.
//   => CONTRACT, stated as an INPUT contract rather than an output one (the
//      `prim_ram_sdp_be` idiom): a consumer MUST NOT present `raddr == waddr`
//      in a cycle where `wen` is high. This is a requirement on the
//      instantiation, not a value this wrapper defines; `rdata` is undefined
//      for that whole cycle, on both sides of the write edge, and the
//      wrapper's behavioral answer (old data, the incidental consequence of a
//      nonblocking write) is NOT a promise and is deliberately untested
//      (rtl/tb/prim_ram_mlab/). Both intended consumers discharge the
//      obligation STRUCTURALLY rather than by argument. Note the obligation
//      binds only reads whose value is CAPTURED: a presented-but-unused read
//      address may name the row being written, because `rdata` is undefined
//      for that cycle and nothing looks at it.
//        * the L1 MSHR metadata banks — the only write is an allocate, which
//          by construction targets a FREE entry, while every CAPTURED read
//          targets a LIVE (valid) entry; free and live are disjoint by the
//          valid vector that selects them. On a cycle a bank's result is not
//          captured its address is a don't-care and may collide, which is the
//          same allowance the write queue below takes when empty;
//        * the memory-interface write queue ring — the write is at the tail
//          and the read is at the head, head != tail whenever the queue is
//          non-empty, a full queue stalls the write rather than performing
//          it, and an empty queue's read is not consumed.
//      A consumer that cannot make an argument of that kind wants
//      `prim_ram_sdp`, not this wrapper.
//
// POWER-UP STATE = CONTENTS ZERO, READ THROUGH TO `rdata`. This wrapper's
// power-up clause is NOT `prim_ram_sdp`'s. [H] Table 2-4 "Initial Power-Up
// Values of Embedded Memory Blocks" splits the MLAB row by output register:
// Used => "Zero (cleared)"; Bypassed => "Read memory contents". [H] Table 2-5
// says the same as a feature row: MLAB power-up state is "Registered output
// ports—Cleared. Unregistered output ports—Read memory contents." [A]
// Table 10 agrees for the whole family: MLAB "Outputs cleared if registered,
// otherwise reads memory contents", with the body text "If output registers
// are not used, MLAB blocks power-up to read the memory contents". This
// wrapper's output is unregistered, so there is no output register to clear
// and the power-up value of `rdata` is whatever the ARRAY holds.
//   What the array holds at power-up is a tool guarantee: [H] "By default, the
// Intel Quartus Prime software initializes the RAM cells in Cyclone V devices
// to zero unless you specify a .mif", and "All memory blocks support
// initialization with a .mif" — the MLAB included ([H] Table 2-5 lists
// "Memory Initialization File (.mif)" as Supported for MLAB). The behavioral
// model's `initial` block reproduces exactly that: contents all-zero, so
// `rdata` reads zero at every address before anything is written, and the two
// rule-5 X-assign modes agree with each other.
//   => CONTRACT: contents power up all-zero and `rdata` presents them, but
//      consumers MUST NOT depend on it — see AMBIGUITY 2. Both intended
//      consumers satisfy the obligation without being asked to: the MSHR banks
//      are read only at indices whose valid bit is set, and the write-queue
//      ring is read only at a head the occupancy counter has admitted, so
//      neither ever reads an entry it has not written.
//
// WIDTH AND DEPTH. `DEPTH` must be a power of two and at least 2, checked at
// elaboration below — the wrapper indexes with a `$clog2(DEPTH)`-bit address
// and a non-power-of-two depth would leave part of that space unmapped rather
// than merely unused. `WIDTH` is unconstrained: unlike the M10K's port-width
// table there is no legal-width list to satisfy, because the mapping slices at
// 20 bits and the last slice is simply partly filled. A width that is not a
// multiple of 20 wastes the remainder of one MLAB and nothing else.
//
// AMBIGUITY 1 (documented, not resolved): WHICH EDGE THE MLAB WRITES ON
// INTERNALLY. The two sources disagree. [A] Table 2 "Write and Read Operations
// Triggering for TriMatrix Memory Blocks" gives MLAB "Falling clock edges" for
// the write operation and "Rising clock edges" for the read, while [A]'s own
// note (2) on that table describes a rising-edge write ("when you write a data
// at the write clock rising edge and after the write operation is complete,
// you see the written data at the output port without the need for a read
// clock rising edge"), and [H] Table 2-5, which is the device-specific and
// newer source, states "Rising clock edges" for MLAB write AND read
// triggering. The conservative reading, adopted: the wrapper's architectural
// contract is a RISING-edge write, per [H]; but because no consulted source
// pins down where inside the cycle the Cyclone V MLAB's internal write pulse
// falls, the same-address prohibition above is stated over the WHOLE write
// cycle rather than over the instant of the edge. A consumer that wanted to
// read an address in the same cycle it is written and merely avoid the edge
// would be relying on the resolution of this ambiguity, which is why no such
// allowance is offered.
//
// AMBIGUITY 2 (documented, not resolved): WHETHER THE ZERO POWER-UP IS A
// DEVICE GUARANTEE OR A TOOL DEFAULT, for an UNREGISTERED output. [H] states
// the zero-fill as software behavior ("the Intel Quartus Prime software
// initializes the RAM cells ... to zero unless you specify a .mif"), and then
// adds a sentence written for registered outputs that cannot apply here: "Even
// if a memory is pre-initialized (for example, using a .mif), it still powers
// up with its output cleared" — there is no output register to clear on this
// wrapper, and [H] Table 2-4's own MLAB/Bypassed row says the opposite ("Read
// memory contents"). So the two statements cannot both be about this
// configuration, and the conservative reading is the one modelled: the
// unregistered output presents array contents from the first instant, and the
// array contains zeros because the tool put them there. That makes the
// zero-read a TOOL-default property, and it is why the contract above carries
// a consumer obligation (never read a never-written entry) on top of the
// modelled value rather than relying on it. Resolving the ambiguity would take
// a statement about the MLAB's configuration-time cell state that no consulted
// source makes; do not resolve it by reading a fit report, which cannot see
// it either.
//
// The behavioral model is verified by rtl/tb/prim_ram_mlab/ in both
// --x-assign 0 and --x-assign unique builds (contract rule 5: the power-up
// initialization below is what makes the two agree). The Quartus mapping is
// verified only by the fit — see MAPPING RATIONALE.
//
// ---------------------------------------------------------------------
// OBSERVED MAPPING (harvested fit, 2026-08-09, probe P28 / rtl-ram-mlab, one
// 640x4 instance). The template maps ONE-TO-ONE: the fitter's RAM summary
// reports this instance as Type "MLAB", Mode "Simple Dual Port", Clock Mode
// "Single Clock", 32 MLABs and 0 M10K blocks at 2,560 implementation bits —
// exactly ceil(640/20) blocks with no padding, no width repacking and no
// displacement into a block. The resource ledger reads 320 ALMs used for
// memory over 32 memory LABs: ten ALMs per MLAB, the geometry rule above,
// fit-confirmed as an equality. 0 DSP. Worst setup slack +0.451 ns against the
// 150 MHz constraint, measured on the path this wrapper exists to sell — a
// registered index, the asynchronous lookup, a shallow combinational consumer,
// a flop.
//
// Three details of the mapping worth recording, because they confirm clauses
// of artifact 4 that no local gate can reach:
//   * The map stage INFERRED an `altdpram` (Info 276038) with `RAM_BLOCK_TYPE`
//     = LUTRAM and `OUTDATA_REG` = UNREGISTERED — i.e. the inference route
//     arrives at the same megafunction, in the same asynchronous-read
//     configuration, that the pre-declared fallback would have instantiated by
//     hand. That is why artifacts 1 and 2 remain one text.
//   * The RAM summary's read-during-write columns (Mixed Width RDW Mode, Port
//     A/B RDW Mode) are EMPTY for this instance. There is no RDW mode to
//     report, which is the physical form of the contract above: the collision
//     value is not a thing the block defines, and `no_rw_check` is what let
//     the fitter say so rather than build fabric around it.
//   * The power-up `initial` block was emitted as a `.mif` and attached to the
//     instance, so the zero contents are explicitly loaded at configuration
//     rather than left to the tool's default fill. That strengthens the
//     modelled power-up value without closing AMBIGUITY 2, which is about the
//     unregistered OUTPUT rather than about the cells.
//
// A round-1 fit at the same geometry measured 32 MLABs too, but with the
// probe's read register absorbed into the block (`OUTDATA_REG` = OUTCLOCK) —
// a free optimization for a consumer that registers the read, and a reminder
// that a consumer's own flop may migrate into the array. The shipped assertion
// is the unregistered-output one.
//
// CONSUMER FITS CONFIRM THE MAPPING AT TWO MORE WIDTHS, AND SHOW THE ABSORPTION
// HAPPENING FOR REAL (2026-08-09, probes P20 and P17). The MSHR metadata banks
// map at 2 x 65 MLABs for WIDTH 1,299 and the write-queue ring at 58 for
// WIDTH 1,152 — `ceil(WIDTH/20)` exactly in both cases, 0 M10K, RDW-mode
// columns empty, a `.mif` attached, `altdpram` inferred each time. The two
// consumers differ in ONE respect the geometry rule does not predict: the
// fitter absorbed BOTH MSHR capture registers into their banks (`Port B Output
// Registers: yes`), because each sits directly on the read, while the write
// ring's output stayed unregistered because a beat slice sits between the read
// and the presenter flop. Absorption is cycle-equivalent — the same register at
// the same edge under the same enable, relocated — so it is not a schedule
// change and needs no consumer allowance. But it DOES change which artifact-4
// clause is in force for that instance: a REGISTERED output powers up
// "Zero (cleared)" ([H] Table 2-4, MLAB/Used row) rather than reading memory
// contents. Both consumers discharge the power-up obligation structurally, so
// either value is safe here; a future consumer that leans on the
// read-the-contents clause must confirm its instance was NOT absorbed, which
// only the fit report can say.
module prim_ram_mlab #(
    parameter int WIDTH = 20,
    parameter int DEPTH = 4     // power of two, >= 2 (see artifact 4)
) (
    input  logic                     clk,
    // Write port. Synchronous, rising edge, gated by wen.
    input  logic                     wen,
    input  logic [$clog2(DEPTH)-1:0] waddr,
    input  logic [WIDTH-1:0]         wdata,
    // Read port. ASYNCHRONOUS: rdata is a combinational function of raddr and
    // the array contents. No read enable exists on an MLAB, and there is no
    // hold behavior to specify. Consumers must never present raddr == waddr
    // while wen is high (artifact 4).
    input  logic [$clog2(DEPTH)-1:0] raddr,
    output logic [WIDTH-1:0]         rdata
);

    // Elaboration guard for the DEPTH rule. Instancing a module that does not
    // exist is the tree's static-assert idiom (see prim_ram_sdp_be): an
    // elaboration $error is rejected outright by the Quartus frontend even
    // when the guard holds, while a missing module is legal in all frontends
    // when the branch is not taken and fatal in both authorities when it is.
    // DEPTH < 2 additionally makes the address ports zero-width and fails at
    // port elaboration first, in whichever frontend gets there.
    generate
    if (DEPTH < 2 || (DEPTH & (DEPTH - 1)) != 0) begin : g_depth_guard
        prim_ram_mlab_depth_must_be_a_power_of_two_of_at_least_two u_static_assert ();
    end
    endgenerate

    // Storage. `ramstyle` steers the fitter to MLABs (rather than an M10K or
    // fabric flops) and is the whole point of the wrapper existing;
    // `no_rw_check` is the read-during-write clause of artifact 4 expressed to
    // the fitter, not a performance hint (see MAPPING RATIONALE). The
    // attribute sits on the DECLARATION, never on a statement: the yosys
    // frontend rejects statement attributes (multi-frontend subset rule).
    (* ramstyle = "MLAB, no_rw_check", ram_style = "distributed" *)
    logic [WIDTH-1:0] mem_q [DEPTH];

    // Power-up state, artifact 4: contents all-zero, which an unregistered
    // read port presents directly. `initial` is permitted ONLY inside
    // rtl/prim/ (rtl/CLAUDE.md rule 5: power-up init lives in the wrappers),
    // and it is required here — LUTRAM has no reset, so this initialization IS
    // the documented power-up value, and it is what makes --x-assign 0 and
    // --x-assign unique agree.
    initial begin
        for (int i = 0; i < DEPTH; i++) begin
            mem_q[i] = '0;
        end
    end

    // The synchronous write. Nothing else touches the array, and there is no
    // read-side state at all.
    always_ff @(posedge clk) begin
        if (wen) begin
            mem_q[waddr] <= wdata;
        end
    end

    // The asynchronous read. This continuous assignment is the read port: no
    // register, no enable, no bypass path around the write. Its value during a
    // same-address write is the incidental old-data answer of the nonblocking
    // write above and is NOT part of the contract (artifact 4).
    assign rdata = mem_q[raddr];

endmodule
