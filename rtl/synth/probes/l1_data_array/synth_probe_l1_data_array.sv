// synth_probe_l1_data_array — standalone fit-assertion top for l1_data_array
// at its default shape (spec §5.2.1 / §5.3 / §5.3.1: 32 lanes, 256 lines of
// 128 bytes as 32 x 32 b, BEAT_LANES = 8 so BEATS = 4). The DUT instantiates
// `l1_bank_array`, which instantiates 32 `prim_ram_sdp_be` wrappers; nothing
// else is below it, so this one fit is the whole unit.
//
// WHAT THIS PROBE EXISTS TO PRICE. Two things at once.
//
//   1. THE STORAGE, as a rule-2 assertion. M10K == 32 and DSP == 0. Thirty-two
//      256x32 byte-enabled banks, one per line word, each fit-confirmed at
//      exactly 1 M10K by P16 — at OUTPUT_REG = 1. This unit needs the output
//      register BYPASSED (the beat schedule reads the array at grant and
//      consumes the line on the next cycle), which the wrapper's AMBIGUITY 2
//      records as lint- and TB-clean but NOT fit-confirmed: no consulted source
//      states whether `byteena_a` is available with `outdata_reg_b`
//      UNREGISTERED. **32 is therefore the interesting number in both
//      directions.** MORE than 32 means the byte-enabled write path decomposed
//      (the P16 round-1 failure: four 256x8 blocks per instance, which at 32
//      instances is 128 blocks against a 32-block budget row) or that a wide
//      fabric structure was inferred into RAM behind the design's back (the P13
//      verdict-sidecar class — the operand record, the result rank and the
//      compose are all wide structures with variable-index access). FEWER means
//      the fitter cross-block-packed same-control slices, the TMEM 64 -> 52
//      mechanism, which would be a budget-row finding rather than a failure.
//
//   2. THE LOGIC, as the resumed lane<->line campaign. P15 measured the
//      compose-in-fabric form of this datapath at 9,739 ALM / slack −4.68 ns,
//      with the gather read cone (~10.6 ns ≈ 94 MHz as-built) the worst family.
//      Compose-in-array removes the line-wide assembly register, the byte-enable
//      accumulator and the compose's feedback arm — the merge now terminates in
//      the M10K's own write port — but it does NOT remove the merge itself: a
//      beat's 8 lanes can still name arbitrary bytes of the line, so the
//      128-byte 8-way priority select keeps its full width. What the ALM number
//      answers is how much of P15's 9.7 K was the register and its loop rather
//      than the select. Slack is the campaign question, not a gate.
//
// ---------------------------------------------------------------------
// HARNESS SHAPE — the P9/P10/P14/P15 lessons, applied from the start.
//
//   - THE STIMULUS DECODE IS REGISTERED. Every DUT input is a flop output: the
//     command fields are bare slices of one shift register, with ZERO logic
//     between the flop and the DUT pin. The single exception is cmd_valid,
//     qualified by !cmd_stall — one flop-to-flop gate through the DUT's own
//     backward wire, which is the structural obligation a real producer carries
//     rather than a decode. Presenting a command while cmd_stall is high is the
//     one input-contract violation that would change what the measured circuit
//     does: it would let a grant land mid-operation, and — the reason it
//     matters MORE here than it did for the fabric-only form — it would let the
//     array's read and write ports be enabled in the same cycle, which the
//     unit's PORT SERIALIZATION argument exists to make unreachable.
//   - THE STIMULUS MUST BE DISTINCT BITS. The per-lane byte offsets ARE the
//     routing decision: a replicated or constant offset field would collapse
//     the word decode, the gather cone, the compose and the byte shaping at
//     once — every structure this probe exists to measure. The row field must
//     also move, or the fitter sees a constant address on all 32 banks.
//   - THERE IS NO STALL STORM, and its absence is structural. l1_data_array has
//     no `stall` / clock-enable port: the fixed beat sequencer runs to
//     completion once granted (spec §5.3.1 — no early exit, no
//     population-dependent control), so the CE-network artifact that cost P10
//     its first pass cannot arise here.
//   - THE DUT'S ONE COMBINATIONAL OUTPUT GETS A ZERO-LOGIC CAPTURE FLOP.
//     cmd_stall terminates in one register, which is its real consumer shape
//     (the cache controller's command-accept term), and that keeps it
//     register-terminated for STA without hanging a fold tree off it.
//   - THE OUTPUT FOLD IS PIPELINED, and the wide result bus is folded in
//     128-bit partials rather than one tree. A single 1,024-input XOR is ~10 LUT
//     levels of pure harness artifact, which is exactly the failure mode that
//     cost P9 two fits.
//
// Synthesis-only: never simulated, never part of the SM. Probe assertions live
// in expected.json, checked by ../common/parse_fit.py. Written to the
// conservative multi-frontend subset (explicit widths, no apostrophe casts):
// Quartus Lite is one of the consumers.
module synth_probe_l1_data_array #(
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
    localparam int unsigned LINES      = 256;
    localparam int unsigned LINE_WORDS = 32;
    localparam int unsigned WORD_W     = 32;
    localparam int unsigned TAG_W      = 16;

    localparam int unsigned WORD_BYTES = WORD_W / 8;                  // 4
    localparam int unsigned LINE_BYTES = LINE_WORDS * WORD_BYTES;     // 128
    localparam int unsigned OFF_W      = $clog2(LINE_BYTES);          // 7
    localparam int unsigned OFF_BITS   = LANES * OFF_W;               // 224
    localparam int unsigned DATA_BITS  = LANES * WORD_W;              // 1024
    localparam int unsigned ROW_W      = $clog2(LINES);               // 8

    // Field placement inside the stimulus register. The 1,024-bit command
    // payload occupies the low window; offsets, mask, tag, row and the five
    // control bits follow.
    localparam int unsigned OFF_LSB  = DATA_BITS;                     // 1024
    localparam int unsigned MASK_LSB = OFF_LSB + OFF_BITS;            // 1248
    localparam int unsigned TAG_LSB  = MASK_LSB + LANES;              // 1280
    localparam int unsigned ROW_LSB  = TAG_LSB + TAG_W;               // 1296
    localparam int unsigned CTL_LSB  = ROW_LSB + ROW_W;               // 1304
    localparam int unsigned STIM_W   = CTL_LSB + 5;                   // 1309

    // Partial folds of 128 bits each over the DUT's one wide output.
    localparam int unsigned PART_W    = 128;
    localparam int unsigned RES_PARTS = DATA_BITS / PART_W;           // 8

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
    logic                 cmd_valid;
    logic                 cmd_stall;
    logic                 out_valid_q;
    logic [1:0]           out_op_q;
    logic [DATA_BITS-1:0] out_data_q;
    logic [LANES-1:0]     out_mask_q;
    logic [TAG_W-1:0]     out_tag_q;

    // The one legality gate: a command is presented only when the port can
    // take it (the DUT's INPUT CONTRACTS list).
    assign cmd_valid = req_q && !cmd_stall;

    l1_data_array #(
        .LANES     (LANES),
        .BEAT_LANES(BEAT_LANES),
        .LINES     (LINES),
        .LINE_WORDS(LINE_WORDS),
        .WORD_W    (WORD_W),
        .TAG_W     (TAG_W)
    ) u_array (
        .clk          (clk),
        .rst_n        (rst_n),
        .cmd_valid_q  (cmd_valid),
        .cmd_op_q     (stim_q[CTL_LSB +: 2]),
        .cmd_size_q   (stim_q[CTL_LSB+2 +: 2]),
        .cmd_signed_q (stim_q[CTL_LSB+4]),
        .cmd_mask_q   (stim_q[MASK_LSB +: LANES]),
        .cmd_row_q    (stim_q[ROW_LSB +: ROW_W]),
        .cmd_off_q    (stim_q[OFF_LSB +: OFF_BITS]),
        .cmd_payload_q(stim_q[0 +: DATA_BITS]),
        .cmd_tag_q    (stim_q[TAG_LSB +: TAG_W]),
        .out_valid_q  (out_valid_q),
        .out_op_q     (out_op_q),
        .out_data_q   (out_data_q),
        .out_mask_q   (out_mask_q),
        .out_tag_q    (out_tag_q),
        .cmd_stall    (cmd_stall)
    );

    // ---- output capture + fold --------------------------------------------
    // Stage 1a: per-bit capture of the one output that leaves the unit
    // combinationally, with nothing between the DUT pin and the flop.
    logic stall_cap_q;

    // Stage 1b: partial folds over the registered outputs. The wide bus is
    // split into PART_W-bit partials so no fold exceeds ~3 LUT levels.
    logic [RES_PARTS-1:0] fold_res_q;
    logic                 fold_meta_q;

    // Stage 2: one combine flop, which drives the (virtual) output pin.
    logic fold_q;

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            stall_cap_q <= 1'b0;
            fold_res_q  <= '0;
            fold_meta_q <= 1'b0;
            fold_q      <= 1'b0;
        end else begin
            stall_cap_q <= cmd_stall;
            for (int unsigned k = 0; k < RES_PARTS; k++) begin
                fold_res_q[k] <= ^out_data_q[k*PART_W +: PART_W];
            end
            fold_meta_q <= ^{out_valid_q, out_op_q, out_mask_q, out_tag_q};
            fold_q      <= (^fold_res_q) ^ fold_meta_q ^ stall_cap_q;
        end
    end

    assign dout = fold_q;

endmodule
