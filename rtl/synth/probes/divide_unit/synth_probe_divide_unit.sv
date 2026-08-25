// synth_probe_divide_unit — standalone fit probe for the narrow iterative
// divide unit + local dispatch controller (spec §4.5/§4.6): the 4-lane /
// 8-sequential-group radix-2 early-out divider with its single completion
// slot, reserved-slot down-counter, and the §4.6/§4.7 dv_* client face.
//
// WHAT THIS PROBE EXISTS TO ANSWER. Three things.
//
//   1. STORAGE PURITY, as a design rule: m10k == 0, mlab == 0, dsp == 0.
//      The narrow unit instantiates NO storage wrapper — the operand ranks,
//      lane state, drain registers and the down-counter are all flops, and
//      a restoring divider is subtract/select fabric. Any block anywhere is
//      behind-the-back inference (rule 2).
//
//   2. THE FABRIC PRICE of the narrow datapath, measured not bracketed:
//      ~2 Kb of operand capture, 4 lanes x (a 34-bit trial subtract, the
//      cursor select, two conditional negates, ~165 state flops), the 8:1
//      group operand select, and the 1,064-bit drain rank. This is the
//      number the resource-pressure ledger needs against the wide
//      datapath's measured price.
//
//   3. THE TIMING, as a gate — worst_setup_slack_ns >= 0 at 150 MHz
//      (leaf-unit policy, standard effort). Pre-registered watch classes:
//      (a) the INIT cone — the registered group pointer's 8:1 operand
//      select -> sign/magnitude negate -> per-bit msb reductions ->
//      cursor_q (the deepest single-cycle cone by construction);
//      (b) the ITERATION recurrence — the pre-registered abit_q into the
//      34-bit subtract -> keep/restore mux -> r_q;
//      (c) the FIXUP fan-out — 4 conditional negates steering the 8-way
//      group demux into the 1,024-bit drain rank's enables.
//
// The freeze is REGISTERED backward: wb_stall_q arrives from the arbiter's
// flop bank, so it is a plain registered input here and the stimulus flop
// driving it stands where a replica stands.
//
// HARNESS SHAPE — the standing probe rules (the P35 idiom): shift-chain
// stimulus, a dont_merge input re-rank (parallel, freely placeable
// launches — the real face is opcol's rank and the GPRF's M10K read
// registers), a direct output capture rank (zero logic off the pins — the
// dv face stands where the arbiter's winner mux loads it), and a two-level
// fold. dv_take is gated by dv_valid_q inside the probe, mirroring the
// arbiter's w_div term (div_front is part of the grant cone in-system).
module synth_probe_divide_unit (
    input  logic clk,
    input  logic rst_n,
    input  logic din,
    output logic dout
);

    localparam int unsigned BUNDLE_W  = dispatch_pkg::BUNDLE_W;    // 128
    localparam int unsigned OPERAND_W = dispatch_pkg::OPERAND_W;   // 1024
    localparam int unsigned WARP_W    = dispatch_pkg::WARP_W;
    localparam int unsigned DEST_W    = dispatch_pkg::DEST_W;
    localparam int unsigned LANES     = dispatch_pkg::LANES;

    // ---- narrow stimulus: valid + stall + take taps -------------------------
    localparam int unsigned CTRL_W = 24;
    logic [CTRL_W-1:0]   ctrl_q;
    logic [BUNDLE_W-1:0] bundle_q;
    logic                dp_v_q;
    logic                stall_q;
    logic                take_q;
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            ctrl_q   <= '0;
            bundle_q <= '0;
            dp_v_q   <= 1'b0;
            stall_q  <= 1'b0;
            take_q   <= 1'b0;
        end else begin
            ctrl_q   <= {ctrl_q[CTRL_W-2:0], din};
            bundle_q <= {bundle_q[BUNDLE_W-2:0], ctrl_q[7]};
            dp_v_q   <= ctrl_q[3] ^ din;
            stall_q  <= ctrl_q[11] ^ din;
            take_q   <= ctrl_q[17] ^ din;
        end
    end

    // ---- wide stimulus: one chain, disjoint slices per operand face ---------
    localparam int unsigned D_RS1  = 0;
    localparam int unsigned D_RS2  = D_RS1 + OPERAND_W;
    localparam int unsigned DATA_W = D_RS2 + OPERAND_W;            // 2048
    logic [DATA_W-1:0] data_q;
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            data_q <= '0;
        end else begin
            data_q <= {data_q[DATA_W-2:0], ctrl_q[23]};
        end
    end

    // ---- the input re-rank: parallel, freely placeable ----------------------
    // dont_merge is LOAD-BEARING: rank bit i and chain bit i+1 share the
    // same D-input, so without it the fitter merges the rank back into the
    // chain and the DUT launches from mid-chain flops (the P25/P35 harness
    // class).
    (* dont_merge *) logic [BUNDLE_W-1:0] bundle_r_q;
    (* dont_merge *) logic [DATA_W-1:0]   data_r_q;
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            bundle_r_q <= '0;
            data_r_q   <= '0;
        end else begin
            bundle_r_q <= bundle_q;
            data_r_q   <= data_q;
        end
    end

    // ---- DUT ---------------------------------------------------------------
    logic                 dv_valid_q;
    logic                 dv_due_q;
    logic [WARP_W-1:0]    dv_warp_q;
    logic [DEST_W-1:0]    dv_dest_q;
    logic [LANES-1:0]     dv_mask_q;
    logic [OPERAND_W-1:0] dv_data_q;
    logic                 busy_q;

    divide_unit u_div (
        .clk         (clk),
        .rst_n       (rst_n),
        .dp_valid_q  (dp_v_q),
        .dp_bundle_q (dispatch_pkg::dispatch_bundle_t'(bundle_r_q)),
        .dp_rs1_q    (data_r_q[D_RS1 +: OPERAND_W]),
        .dp_rs2_q    (data_r_q[D_RS2 +: OPERAND_W]),
        .dv_valid_q  (dv_valid_q),
        .dv_due_q    (dv_due_q),
        .dv_warp_q   (dv_warp_q),
        .dv_dest_q   (dv_dest_q),
        .dv_mask_q   (dv_mask_q),
        .dv_data_q   (dv_data_q),
        .busy_q      (busy_q),
        .dv_take     (take_q && dv_valid_q),
        .wb_stall_q  (stall_q)
    );

    // ---- output capture rank + fold ----------------------------------------
    localparam int unsigned CAP_W = 3 + WARP_W + DEST_W + LANES + OPERAND_W;
    logic [CAP_W-1:0] out_cap_q;
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            out_cap_q <= '0;
        end else begin
            out_cap_q <= {dv_valid_q, dv_due_q, busy_q, dv_warp_q, dv_dest_q,
                          dv_mask_q, dv_data_q};
        end
    end

    localparam int unsigned FOLD_PARTS  = 8;
    localparam int unsigned FOLD_PART_W = (CAP_W + FOLD_PARTS - 1)
                                          / FOLD_PARTS;
    localparam int unsigned FOLD_PAD_W  = FOLD_PARTS * FOLD_PART_W;

    logic [FOLD_PAD_W-1:0] fold_src;
    assign fold_src = {{(FOLD_PAD_W - CAP_W){1'b0}}, out_cap_q};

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
