// synth_probe_line_port — standalone fit-assertion top for line_port_net at
// its default shape (spec §5.2.1 / §5.3 / §5.3.1: 32 lanes, a 128-byte line as
// 32 x 32 b, BEAT_LANES = 8 so BEATS = 4). The DUT has no submodules, no
// package and no rtl/prim/ wrapper, so this one fit is the whole unit.
//
// WHAT THIS PROBE EXISTS TO PRICE. The P11 calibration priced an arbitrary
// 32-lane x 32-word crossbar at ~11 K ALUT PER DIRECTION and named "the L1's
// coalescer" as the next danger shape. This network is the answer to that
// finding: one beat-serialized 8-lane network shared by both directions, with
// the line register, the result rank, the operand record, the sequencer, the
// beat-group mux rank and the word decode all single-copy. The prediction under
// test is roughly 3-6 K ALM total; a result near the P11 number would mean the
// beat serialization bought nothing and the shape is still unaffordable.
//
// RESOURCES ARE A RULE-2 ASSERTION, not the question. M10K == 0 and DSP == 0:
// the line register (1,024 b), the result rank (1,024 b), the operand record
// (~1,300 b) and the byte-enable accumulator (128 b) are all fabric flops by
// design, and every one of them is a wide structure with a variable-index write
// or read — exactly the pattern that gets inferred into block RAM behind the
// design's back (the P13 verdict-sidecar failure). ANY M10K is that bug. ALM,
// registers and slack are harvest MEASUREMENTS, not gated assertions: nothing
// has measured this shape, so there is no number to assert against yet.
//
// THE TIMING QUESTION is which of the two fabrics carries the period:
//
//   1. THE GATHER READ CONE. Eight 32-way one-hot AND-OR selects of 32 b out of
//      the line register, each followed by a 4:1 byte rotate and a size/sign
//      extend, terminating in the result rank. Register to register, ~6 levels
//      of logic over a 1,024-bit source that the fitter must place as one
//      block.
//   2. THE SCATTER WRITE CONE. 128 byte-wide 8-way PRIORITY selects (the
//      highest-indexed lane of the beat wins each byte), fed by the same decode
//      and by the per-lane byte placement, terminating in the line register
//      itself — line_q -> write fabric -> line_q is the one loop in the unit,
//      and it must close in a cycle for the fixed beat sequencer to hold.
//
// The beat-group mux rank sits ahead of BOTH: a BEATS:1 select over the operand
// record's 224 offset bits, 32 active bits and 1,024 data bits, driven by a
// beat one-hot. It is shared, so if it turns out to carry the period the cost
// of fixing it (a rank between the group mux and the fabrics) is one cycle of
// latency for both directions at once.
//
// ---------------------------------------------------------------------
// HARNESS SHAPE — the P9/P10/P14 lessons, applied from the start.
//
//   - THE STIMULUS DECODE IS REGISTERED. Every DUT input is a flop output: the
//     command fields are bare slices of one shift register, with ZERO logic
//     between the flop and the DUT pin. The single exception is cmd_valid,
//     qualified by !cmd_stall — one flop-to-flop gate through the DUT's own
//     backward wire, which is the structural obligation a real producer carries
//     rather than a decode. Presenting a command while cmd_stall is high is the
//     one input-contract violation that would change what the measured circuit
//     does (it would let a grant land mid-operation).
//   - THE STIMULUS MUST BE DISTINCT BITS. The per-lane byte offsets ARE the
//     routing decision: a replicated or constant offset field would collapse
//     the word decode, both fabrics and the byte shaping at once — every
//     structure this probe exists to measure. The shift register is therefore
//     sized to the offsets, mask, tag, line and control together, and the lane
//     store data is taken as a SECOND, differently-aligned 1,024-bit window of
//     the same register rather than as its own 1,024 flops: the two feed
//     disjoint cones (the line feeds the gather mux and the scatter merge
//     default; the data feeds the byte placement), so a shared window collapses
//     nothing while halving the scaffolding's flop count.
//   - THERE IS NO STALL STORM, and its absence is structural. line_port_net has
//     no `stall` / clock-enable port: the fixed beat sequencer runs to
//     completion once granted (spec §5.3.1 — no early exit, no
//     population-dependent control), so the CE-network artifact that cost P10
//     its first pass cannot arise here.
//   - THE DUT'S ONE COMBINATIONAL OUTPUT GETS A ZERO-LOGIC CAPTURE FLOP.
//     cmd_stall terminates in one register, which is its real consumer shape
//     (the L1's command-accept term), and that keeps it register-terminated for
//     STA without hanging a fold tree off it.
//   - THE OUTPUT FOLD IS PIPELINED, and every wide bus is folded in 128-bit
//     partials rather than one tree — EIGHT for the 1,024-bit result bus, ONE
//     for the 128-bit byte-enable vector. A single 1,024-input XOR is ~10 LUT
//     levels of pure harness artifact, which is exactly the failure mode that
//     cost P9 two fits.
//
// Synthesis-only: never simulated, never part of the SM. Probe assertions live
// in expected.json, checked by ../common/parse_fit.py. Written to the
// conservative multi-frontend subset (explicit widths, no apostrophe casts):
// Quartus Lite is one of the consumers.
module synth_probe_line_port #(
    // Forwarded to the DUT. 8 is the shape the perf-sim experiment validated;
    // 32 is the degenerate one-beat anchor.
    parameter int unsigned BEAT_LANES = 8
) (
    input  logic clk,
    input  logic rst_n,
    input  logic din,
    output logic dout
);

    localparam int unsigned LANES      = 32;
    localparam int unsigned LINE_WORDS = 32;
    localparam int unsigned WORD_W     = 32;
    localparam int unsigned TAG_W      = 16;

    localparam int unsigned WORD_BYTES = WORD_W / 8;                  // 4
    localparam int unsigned LINE_BITS  = LINE_WORDS * WORD_W;         // 1024
    localparam int unsigned LINE_BYTES = LINE_WORDS * WORD_BYTES;     // 128
    localparam int unsigned OFF_W      = $clog2(LINE_BYTES);          // 7
    localparam int unsigned OFF_BITS   = LANES * OFF_W;               // 224
    localparam int unsigned DATA_BITS  = LANES * WORD_W;              // 1024

    // Field placement inside the stimulus register. The line occupies the low
    // window; offsets, mask, tag and the four control bits follow. The lane
    // store data is the TOP 1,024 bits — a differently-aligned window over the
    // same flops (see the header).
    localparam int unsigned OFF_LSB  = LINE_BITS;                     // 1024
    localparam int unsigned MASK_LSB = OFF_LSB + OFF_BITS;            // 1248
    localparam int unsigned TAG_LSB  = MASK_LSB + LANES;              // 1280
    localparam int unsigned CTL_LSB  = TAG_LSB + TAG_W;               // 1296
    localparam int unsigned STIM_W   = CTL_LSB + 4;                   // 1300

    // Partial folds of 128 bits each over the DUT's two wide outputs.
    localparam int unsigned PART_W    = 128;
    localparam int unsigned RES_PARTS = DATA_BITS / PART_W;           // 8
    localparam int unsigned BE_PARTS  = LINE_BYTES / PART_W;          // 1

    // ---- stimulus ---------------------------------------------------------
    // One command-wide shift register supplies every DUT data input (all
    // distinct bits — see the header); one more flop off its top bit supplies
    // the request level.
    logic [STIM_W-1:0] stim_q;
    logic              req_q;
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            stim_q <= '0;
            req_q  <= 1'b0;
        end else begin
            stim_q <= {stim_q[STIM_W-2:0], din};
            req_q  <= stim_q[STIM_W-1] ^ din;
        end
    end

    // ---- DUT --------------------------------------------------------------
    logic                  cmd_valid;
    logic                  cmd_stall;
    logic                  out_valid_q;
    logic                  out_dir_q;
    logic [DATA_BITS-1:0]  out_data_q;
    logic [LANES-1:0]      out_mask_q;
    logic [LINE_BYTES-1:0] out_be_q;
    logic [TAG_W-1:0]      out_tag_q;

    // The one legality gate: a command is presented only when the network can
    // take it (the DUT's INPUT CONTRACTS list).
    assign cmd_valid = req_q && !cmd_stall;

    line_port_net #(
        .LANES     (LANES),
        .BEAT_LANES(BEAT_LANES),
        .LINE_WORDS(LINE_WORDS),
        .WORD_W    (WORD_W),
        .TAG_W     (TAG_W)
    ) u_net (
        .clk         (clk),
        .rst_n       (rst_n),
        .cmd_valid_q (cmd_valid),
        .cmd_dir_q   (stim_q[CTL_LSB]),
        .cmd_size_q  (stim_q[CTL_LSB+1 +: 2]),
        .cmd_signed_q(stim_q[CTL_LSB+3]),
        .cmd_mask_q  (stim_q[MASK_LSB +: LANES]),
        .cmd_off_q   (stim_q[OFF_LSB +: OFF_BITS]),
        .cmd_data_q  (stim_q[STIM_W-1 -: DATA_BITS]),
        .cmd_line_q  (stim_q[LINE_BITS-1:0]),
        .cmd_tag_q   (stim_q[TAG_LSB +: TAG_W]),
        .out_valid_q (out_valid_q),
        .out_dir_q   (out_dir_q),
        .out_data_q  (out_data_q),
        .out_mask_q  (out_mask_q),
        .out_be_q    (out_be_q),
        .out_tag_q   (out_tag_q),
        .cmd_stall   (cmd_stall)
    );

    // ---- output capture + fold --------------------------------------------
    // Stage 1a: per-bit capture of the one output that leaves the unit
    // combinationally, with nothing between the DUT pin and the flop.
    logic stall_cap_q;

    // Stage 1b: partial folds over the registered outputs. Each wide bus is
    // split into PART_W-bit partials so no fold exceeds ~3 LUT levels.
    logic [RES_PARTS-1:0] fold_res_q;
    logic [BE_PARTS-1:0]  fold_be_q;
    logic                 fold_meta_q;

    // Stage 2: one combine flop, which drives the (virtual) output pin.
    logic fold_q;

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            stall_cap_q <= 1'b0;
            fold_res_q  <= '0;
            fold_be_q   <= '0;
            fold_meta_q <= 1'b0;
            fold_q      <= 1'b0;
        end else begin
            stall_cap_q <= cmd_stall;
            for (int unsigned k = 0; k < RES_PARTS; k++) begin
                fold_res_q[k] <= ^out_data_q[k*PART_W +: PART_W];
            end
            for (int unsigned k = 0; k < BE_PARTS; k++) begin
                fold_be_q[k] <= ^out_be_q[k*PART_W +: PART_W];
            end
            fold_meta_q <= ^{out_valid_q, out_dir_q, out_mask_q, out_tag_q};
            fold_q      <= (^fold_res_q) ^ (^fold_be_q) ^ fold_meta_q
                           ^ stall_cap_q;
        end
    end

    assign dout = fold_q;

endmodule
