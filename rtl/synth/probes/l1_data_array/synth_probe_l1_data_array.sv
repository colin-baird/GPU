// synth_probe_l1_data_array — standalone fit-assertion top for l1_data_array
// at its default shape (spec §5.2.1 / §5.3 / §5.3.1: 32 lanes, 256 lines of
// 128 bytes as 32 x 32 b, BEAT_LANES = 8 so BEATS = 4). The DUT instantiates
// `l1_bank_array`, which instantiates 32 `prim_ram_sdp_be` wrappers; nothing
// else is below it, so this one fit is the whole unit.
//
// WHAT THIS PROBE EXISTS TO PRICE. Two things at once.
//
//   1. THE STORAGE, as a rule-2 assertion. M10K == 32 and DSP == 0. Thirty-two
//      256x32 byte-enabled banks, one per line word. Both output-register
//      settings are now fit-confirmed at this geometry — P16 round 2 at
//      OUTPUT_REG = 1 and P18 round 1 at OUTPUT_REG = 0, one block per instance
//      either way (which is what resolved the wrapper's AMBIGUITY 2) — so the
//      unit's move back to OUTPUT_REG = 1 is a schedule decision that must not
//      move this number. **32 stays the interesting number in both
//      directions.** MORE than 32 means the byte-enabled write path decomposed
//      (the P16 round-1 failure: four 256x8 blocks per instance, which at 32
//      instances is 128 blocks against a 32-block budget row) or that a wide
//      fabric structure was inferred into RAM behind the design's back (the P13
//      verdict-sidecar class — the operand record, the fill line source and the
//      compose are all wide structures with variable-index access). FEWER means
//      the fitter cross-block-packed same-control slices,
//      the TMEM 64 -> 52 mechanism, which would be a budget-row finding rather
//      than a failure.
//
//   2. THE LOGIC AND THE SCHEDULE, as the resumed lane<->line campaign. Round 1
//      answered the ALM question — 8,638 against P15's compose-in-fabric 9,739,
//      so the line register and its feedback loop were only ~1.1 K and the
//      byte-priority select, which compose-in-array keeps at full width, is the
//      store compose's dominant cost — and left timing as the campaign: −5.764
//      ns, every top pair launching from the banks' flow-through read path
//      (~9.4–9.7 ns of data delay plus ~2.5 ns of adverse block->fabric clock
//      skew) into the gather side's terminating rank. Round 2 restored the
//      banks' output register
//      and shifted the beat schedule one cycle for it, which took that launch
//      segment and its skew off the path at the source and reached −4.192 ns,
//      leaving the PURE FABRIC gather cone — word decode, AND-OR over the line
//      source, byte rotate, size/sign extend — as the worst family. Round 3
//      splits that cone: the routing half ends in a narrow mid-rank, the
//      shaping half launches from it, at +1 further cycle of port latency and
//      no change to the regrant cadence. What this run measures is whether the
//      cut landed where the delay was. Slack is the campaign question, not a
//      gate.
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
//     also move, or the fitter sees a constant address on all 32 banks. The
//     STORE PAYLOAD BEAT and the FILL BEAT are two differently-aligned windows
//     of the same register (the P15 idiom): both reach the bank write port,
//     through the two arms of its mux, so they must not be the same bits.
//   - THE LOW 1,024-BIT WINDOW IS A POOL, NOT A PIN. The payload pin is one
//     256-bit beat now, but the stimulus register keeps the line-sized low
//     window it always had: the two 256-bit beat pins take differently-aligned
//     slices of it, and every bit of it stays live because the register is a
//     shift chain terminating in the request level. Freezing the harness
//     geometry across the reshape is deliberate — it keeps the whole of this
//     probe's register delta attributable to the DUT.
//   - THERE IS NO STALL STORM, and its absence is structural. l1_data_array has
//     no `stall` / clock-enable port: the fixed beat sequencer runs to
//     completion once granted (spec §5.3.1 — no early exit, no
//     population-dependent control), so the CE-network artifact that cost P10
//     its first pass cannot arise here.
//   - THE COMPOSE TAP IS FOLDED LIKE THE WRITEBACK BEAT RANK. It is a
//     1,152-bit registered output off the store side's merge, so leaving it
//     unloaded would delete the merge's second fan-out and understate the cone
//     this probe exists to price. The gather side's export is the narrower of
//     the two now — one beat of BEAT_LANES words plus its placement — and it is
//     folded whole for the same reason.
//   - THE DUT'S TWO COMBINATIONAL OUTPUTS GET ZERO-LOGIC CAPTURE FLOPS.
//     cmd_stall and the fill skid's per-beat pop terminate in one register
//     each, which is their real consumer shape (the cache controller's
//     command-accept term; the FIFO's pop enable), and that keeps them
//     register-terminated for STA without hanging a fold tree off them.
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

    // Field placement inside the stimulus register. A line-sized pool occupies
    // the low window and the two 256-bit beat pins take slices of it; offsets,
    // mask, tag, row and the six control bits follow (the sixth is the
    // compose-only flag).
    localparam int unsigned OFF_LSB  = DATA_BITS;                     // 1024
    localparam int unsigned MASK_LSB = OFF_LSB + OFF_BITS;            // 1248
    localparam int unsigned TAG_LSB  = MASK_LSB + LANES;              // 1280
    localparam int unsigned ROW_LSB  = TAG_LSB + TAG_W;               // 1296
    localparam int unsigned CTL_LSB  = ROW_LSB + ROW_W;               // 1304
    localparam int unsigned STIM_W   = CTL_LSB + 6;                   // 1310

    // The two beat pins, each one phase group wide — BEAT_LANES * WORD_W by
    // construction, the width the unit's own beat schedule fixes. The store
    // payload beat sits at the bottom of the pool and the fill beat at an
    // offset inside it, so the two arms of the bank write port's mux are
    // driven by different flops (see the header).
    localparam int unsigned PAY_BEAT_W    = BEAT_LANES * WORD_W;
    localparam int unsigned PAY_BEAT_LSB  = 0;
    localparam int unsigned FILL_BEAT_W   = BEAT_LANES * WORD_W;
    localparam int unsigned FILL_BEAT_LSB = 137;

    // Partial folds of 128 bits each over the DUT's wide outputs: the
    // writeback beat rank's data and the compose tap's line data.
    localparam int unsigned PART_W    = 128;
    localparam int unsigned BEAT_BITS = BEAT_LANES * WORD_W;          // 256
    localparam int unsigned BEATS     = LANES / BEAT_LANES;           // 4
    localparam int unsigned WBB_PARTS = BEAT_BITS / PART_W;           // 2
    localparam int unsigned TAP_PARTS = DATA_BITS / PART_W;           // 8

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
    logic [LANES-1:0]     out_mask_q;
    logic [TAG_W-1:0]     out_tag_q;
    logic                 wbb_valid_q;
    logic [BEAT_BITS-1:0] wbb_data_q;
    logic [BEAT_LANES-1:0] wbb_srv_q;
    logic [BEATS-1:0]     wbb_ph_oh_q;
    logic                 wbb_last_q;
    logic [TAG_W-1:0]     wbb_tag_q;
    logic                 tap_valid_q;
    logic [DATA_BITS-1:0] tap_data_q;
    logic [LINE_BYTES-1:0] tap_be_q;
    logic                 tap_last_q;
    logic                 fill_beat_taken;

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
        .cmd_compose_only_q(stim_q[CTL_LSB+5]),
        .cmd_size_q   (stim_q[CTL_LSB+2 +: 2]),
        .cmd_signed_q (stim_q[CTL_LSB+4]),
        .cmd_mask_q   (stim_q[MASK_LSB +: LANES]),
        .cmd_row_q    (stim_q[ROW_LSB +: ROW_W]),
        .cmd_off_q    (stim_q[OFF_LSB +: OFF_BITS]),
        .cmd_payload_beat_q(stim_q[PAY_BEAT_LSB +: PAY_BEAT_W]),
        .cmd_tag_q    (stim_q[TAG_LSB +: TAG_W]),
        .fill_beat_data_q(stim_q[FILL_BEAT_LSB +: FILL_BEAT_W]),
        .out_valid_q  (out_valid_q),
        .out_op_q     (out_op_q),
        .out_mask_q   (out_mask_q),
        .out_tag_q    (out_tag_q),
        .wbb_valid_q  (wbb_valid_q),
        .wbb_data_q   (wbb_data_q),
        .wbb_srv_q    (wbb_srv_q),
        .wbb_ph_oh_q  (wbb_ph_oh_q),
        .wbb_last_q   (wbb_last_q),
        .wbb_tag_q    (wbb_tag_q),
        .tap_valid_q  (tap_valid_q),
        .tap_data_q   (tap_data_q),
        .tap_be_q     (tap_be_q),
        .tap_last_q   (tap_last_q),
        .fill_beat_taken(fill_beat_taken),
        .cmd_stall    (cmd_stall)
    );

    // ---- output capture + fold --------------------------------------------
    // Stage 1a: per-bit capture of the one output that leaves the unit
    // combinationally, with nothing between the DUT pin and the flop.
    logic stall_cap_q;
    logic fill_pop_cap_q;

    // Stage 1b: partial folds over the registered outputs. The wide bus is
    // split into PART_W-bit partials so no fold exceeds ~3 LUT levels.
    logic [WBB_PARTS-1:0] fold_wbb_q;
    logic [TAP_PARTS-1:0] fold_tap_q;
    logic                 fold_meta_q;

    // Stage 2: one combine flop, which drives the (virtual) output pin.
    logic fold_q;

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            stall_cap_q    <= 1'b0;
            fill_pop_cap_q <= 1'b0;
            fold_wbb_q  <= '0;
            fold_tap_q  <= '0;
            fold_meta_q <= 1'b0;
            fold_q      <= 1'b0;
        end else begin
            stall_cap_q    <= cmd_stall;
            fill_pop_cap_q <= fill_beat_taken;
            for (int unsigned k = 0; k < WBB_PARTS; k++) begin
                fold_wbb_q[k] <= ^wbb_data_q[k*PART_W +: PART_W];
            end
            for (int unsigned k = 0; k < TAP_PARTS; k++) begin
                fold_tap_q[k] <= ^tap_data_q[k*PART_W +: PART_W];
            end
            fold_meta_q <= ^{out_valid_q, out_op_q, out_mask_q, out_tag_q,
                             wbb_valid_q, wbb_srv_q, wbb_ph_oh_q, wbb_last_q,
                             wbb_tag_q,
                             tap_valid_q, tap_last_q, tap_be_q};
            fold_q      <= (^fold_wbb_q) ^ (^fold_tap_q) ^ fold_meta_q
                           ^ stall_cap_q ^ fill_pop_cap_q;
        end
    end

    assign dout = fold_q;

endmodule
