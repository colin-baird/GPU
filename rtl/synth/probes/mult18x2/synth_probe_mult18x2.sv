// synth_probe_mult18x2 — standalone fit assertion for the
// prim_mult18x2_s_p2 wrapper (rtl/CLAUDE.md rule 2, artifact 3): one signed
// sum-of-two-18x18 instance, registered on both sides, alone on the device.
//
// WHAT THIS PROBE EXISTS TO ANSWER. One question, in two parts.
//
//   1. DOES A SUM-OF-TWO MAP TO ONE BLOCK? The wrapper's whole premise is
//      that a Cyclone V variable-precision DSP block computes both products
//      AND their sum internally, so the pair costs 1 block, not 2 plus a
//      fabric adder. `dsp == 1` is the assertion; `dsp == 2` means the
//      fitter decomposed the sum, which reprices every consumer (an N-lane
//      SFU would buy 2N blocks out of the array's densification headroom,
//      not N).
//
//   2. DO BOTH REGISTER BANKS ABSORB INTO THE BLOCK? The operand bank
//      should land in the DSP input registers and the product-sum bank in
//      the output register bank, leaving ~0 ALM and no fabric arithmetic
//      between them. The failure mode to watch is the measured 33x33
//      behaviour at this width: the fitter retimes the output register INTO
//      the DSP as partial registers and leaves the final add in the
//      consumer's cycle, which shows up as a red path from the DSP into the
//      capture rank rather than as a resource miss. The pre-named remedy is
//      a third, fabric register bank (prim_mult33_s_p3's s_q pattern) — a
//      +1-latency change to the wrapper, and therefore a schedule change
//      for its parents.
//
// Storage is a design rule here: `m10k == 0`, `mlab == 0`. The probe holds
// nothing but shift-chain flops and the capture rank; any block is
// behind-the-back inference.
//
// HARNESS SHAPE — the standing probe rules (the P35 idiom, scaled to one
// wrapper): shift-chain stimulus, a dont_merge input re-rank (parallel,
// freely placeable launches — the real face is the parent unit's operand
// rank), a direct output capture rank (zero logic off the pins), and a
// two-level fold keeping I/O at 3 pins under VIRTUAL_PIN. `en` toggles from
// the chain rather than sitting high: the DSP banks' clock enables are what
// the parent's global freeze rides on, so the probe must exercise them.
//
// Synthesis-only: never simulated, never part of the SM. Probe assertions
// live in expected.json, checked by ../common/parse_fit.py.
module synth_probe_mult18x2 (
    input  logic clk,
    input  logic rst_n,
    input  logic din,
    output logic dout
);

    localparam int unsigned OP_W   = 18;
    localparam int unsigned DATA_W = 4 * OP_W;                     // 72
    localparam int unsigned P_W    = 37;
    localparam int unsigned CTRL_W = 12;

    // ---- narrow stimulus: the en tap ---------------------------------------
    logic [CTRL_W-1:0] ctrl_q;
    logic              en_q;
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            ctrl_q <= '0;
            en_q   <= 1'b0;
        end else begin
            ctrl_q <= {ctrl_q[CTRL_W-2:0], din};
            en_q   <= ctrl_q[5] ^ din;
        end
    end

    // ---- wide stimulus: one chain, disjoint slices per operand -------------
    localparam int unsigned D_A0 = 0;
    localparam int unsigned D_B0 = D_A0 + OP_W;
    localparam int unsigned D_A1 = D_B0 + OP_W;
    localparam int unsigned D_B1 = D_A1 + OP_W;

    logic [DATA_W-1:0] data_q;
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            data_q <= '0;
        end else begin
            data_q <= {data_q[DATA_W-2:0], ctrl_q[CTRL_W-1]};
        end
    end

    // ---- the input re-rank: parallel, freely placeable ----------------------
    // dont_merge is LOAD-BEARING: rank bit i and chain bit i+1 share the
    // same D-input, so without it the fitter merges the rank back into the
    // chain and the DUT launches from mid-chain flops (the P25/P35 harness
    // class).
    (* dont_merge *) logic [DATA_W-1:0] data_r_q;
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            data_r_q <= '0;
        end else begin
            data_r_q <= data_q;
        end
    end

    // ---- DUT ---------------------------------------------------------------
    logic signed [OP_W-1:0] a0;
    logic signed [OP_W-1:0] b0;
    logic signed [OP_W-1:0] a1;
    logic signed [OP_W-1:0] b1;
    assign a0 = data_r_q[D_A0 +: OP_W];
    assign b0 = data_r_q[D_B0 +: OP_W];
    assign a1 = data_r_q[D_A1 +: OP_W];
    assign b1 = data_r_q[D_B1 +: OP_W];

    logic signed [P_W-1:0] p;

    prim_mult18x2_s_p2 u_mult (
        .clk (clk),
        .en  (en_q),
        .a0  (a0),
        .b0  (b0),
        .a1  (a1),
        .b1  (b1),
        .p   (p)
    );

    // ---- output capture rank + fold ----------------------------------------
    logic [P_W-1:0] out_cap_q;
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            out_cap_q <= '0;
        end else begin
            out_cap_q <= p;
        end
    end

    localparam int unsigned FOLD_PARTS  = 4;
    localparam int unsigned FOLD_PART_W = (P_W + FOLD_PARTS - 1) / FOLD_PARTS;
    localparam int unsigned FOLD_PAD_W  = FOLD_PARTS * FOLD_PART_W;

    logic [FOLD_PAD_W-1:0] fold_src;
    assign fold_src = {{(FOLD_PAD_W - P_W){1'b0}}, out_cap_q};

    logic [FOLD_PARTS-1:0] fold_p_q;
    logic                  fold_q;
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            fold_p_q <= '0;
            fold_q   <= 1'b0;
        end else begin
            for (int unsigned k = 0; k < FOLD_PARTS; k++) begin
                fold_p_q[k] <= ^fold_src[k*FOLD_PART_W +: FOLD_PART_W];
            end
            fold_q <= ^fold_p_q;
        end
    end

    assign dout = fold_q;

endmodule
