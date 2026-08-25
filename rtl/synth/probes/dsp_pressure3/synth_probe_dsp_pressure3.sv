// synth_probe_dsp_pressure3 — the three-consumer DSP-pressure fit probe: the
// shipped tensor_array (256 prim_mult8_s_p2 lanes, fit-alone at 112/112
// variable-precision DSP blocks, proven floor 86), the multiply_unit (4
// prim_mult33_s_p3 lanes, fit-measured 12 blocks) and the sfu_unit (2
// prim_mult18x2_s_p2 interpolators, fit-measured 2 blocks) side by side on
// one device. Nominal demand 112 + 12 + 2 = 126 into a 112-block device.
//
// WHAT THIS PROBE EXISTS TO ANSWER — the budget's standing DSP-headroom debt
// (fpga_resource_budget.md § DSP budget; UNTESTED.md "DSP-headroom re-check
// owed when multiply unit/SFU land"), now with BOTH real consumers present.
// P37 answered the two-consumer half YES: under the multiply unit's 12-block
// demand the fitter implicitly re-packed the array 112 -> ~100 blocks, and
// the composed ALM DEFLATED against the standalone-probe sum, so nothing
// spilled into fabric. The SFU's +2 lanes were priced against that precedent
// but never measured beside it. Either:
//   - the fitter re-packs the array further toward its 86 floor and ALL
//     THREE units' multiplies land in <= 112 blocks (dsp le 112, fitter
//     Successful) — the P37 mechanism extends to the third consumer and the
//     SM's whole multiply demand is proven to fit; or
//   - the fit fails to place, or reports dsp == 112 with ALM inflated well
//     beyond the members' standalone sum (the fabric-multiply spill
//     signature) — a geometry decision (fewer multiply/SFU DSP lanes, a
//     fabric multiply somewhere, or array changes) goes to the user with
//     this report as evidence.
// TIMING IS INFORMATIONAL HERE (the composed-probe posture, P37's wording):
// the packing answer, not Fmax under artificial three-unit placement
// pressure, is the deliverable. The three units share no wires in the real
// SM (two independent dispatch-face clients and the tensor staging path), so
// none are composed here.
//
// The freeze is REGISTERED backward: `wb_stall_q` arrives from the arbiter's
// flop bank, so each unit's stall pin is a plain registered input here and
// each unit's skid rank (`fxs_*`) is captured beside its result rank, so
// neither is swept out of the composed ALM number.
//
// HARNESS SHAPE — the standing probe rules (the P35 idiom): shift-chain
// stimulus, a dont_merge input re-rank, direct output capture ranks, a
// two-level fold. Two rules are LOAD-BEARING for the gate this probe asks:
//   - Every data face takes a DISJOINT slice of the stimulus chains,
//     including the two dispatch faces' bundles and operands. Feeding
//     multiply_unit and sfu_unit the same operand flops would invite common
//     subexpression sharing across two DSP-owning datapaths, which is
//     exactly the arithmetic a DSP-count probe must not let the tools merge.
//   - The tl_* load pins are chain-fed, not tied off (the P40 lesson): a
//     write-less table RAM is a contentless ROM, the fitter sweeps it, and
//     the M10K gate would then read zero for the wrong reason.
module synth_probe_dsp_pressure3 (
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
    localparam int unsigned WORD_W    = dispatch_pkg::WORD_W;
    localparam int unsigned LD_ADDR_W = dispatch_pkg::SFU_LD_ADDR_W;  // 11
    localparam int unsigned ROW_W     = tensor_pkg::TENSOR_ROW_BITS;
    localparam int unsigned OUT_ROW_W = tensor_pkg::TENSOR_ARRAY_OUT_ROW_BITS;

    // ---- narrow stimulus: valid + stall + load-enable taps ------------------
    localparam int unsigned CTRL_W = 24;
    logic [CTRL_W-1:0]        ctrl_q;
    logic [2*BUNDLE_W-1:0]    bundle_q;
    logic                     m_v_q;
    logic                     m_stall_q;
    logic                     s_v_q;
    logic                     s_stall_q;
    logic                     tl_wen_q;
    logic                     w_v_q;
    logic                     a_v_q;
    // tensor_array takes the §4.7 freeze as one replica per PE row. The bank
    // is replicated here too, and kept unmerged, so the array's clock-enable
    // structure under this probe is the one the SM builds.
    localparam int T_STALL_REPL = tensor_pkg::TENSOR_ARRAY_DIM;
    (* dont_merge *) logic [T_STALL_REPL-1:0] t_stall_q;
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            ctrl_q    <= '0;
            bundle_q  <= '0;
            m_v_q     <= 1'b0;
            m_stall_q <= 1'b0;
            s_v_q     <= 1'b0;
            s_stall_q <= 1'b0;
            tl_wen_q  <= 1'b0;
            w_v_q     <= 1'b0;
            a_v_q     <= 1'b0;
            t_stall_q <= '0;
        end else begin
            ctrl_q    <= {ctrl_q[CTRL_W-2:0], din};
            bundle_q  <= {bundle_q[2*BUNDLE_W-2:0], ctrl_q[7]};
            m_v_q     <= ctrl_q[3]  ^ din;
            m_stall_q <= ctrl_q[5]  ^ din;
            s_v_q     <= ctrl_q[9]  ^ din;
            s_stall_q <= ctrl_q[11] ^ din;
            tl_wen_q  <= ctrl_q[15] ^ din;
            w_v_q     <= ctrl_q[17] ^ din;
            a_v_q     <= ctrl_q[19] ^ din;
            t_stall_q <= {T_STALL_REPL{ctrl_q[21] ^ din}};
        end
    end

    // ---- bundle chain: disjoint slices per dispatch face --------------------
    localparam int unsigned B_MUL = 0;
    localparam int unsigned B_SFU = B_MUL + BUNDLE_W;

    // ---- wide stimulus: one chain, disjoint slices per data face ------------
    localparam int unsigned D_MRS1 = 0;
    localparam int unsigned D_MRS2 = D_MRS1 + OPERAND_W;
    localparam int unsigned D_SRS1 = D_MRS2 + OPERAND_W;
    localparam int unsigned D_SRS2 = D_SRS1 + OPERAND_W;
    localparam int unsigned D_TLA  = D_SRS2 + OPERAND_W;
    localparam int unsigned D_TLD  = D_TLA + LD_ADDR_W;
    localparam int unsigned D_WROW = D_TLD + WORD_W;
    localparam int unsigned D_AROW = D_WROW + ROW_W;
    localparam int unsigned DATA_W = D_AROW + ROW_W;               // 4395
    logic [DATA_W-1:0] data_q;
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            data_q <= '0;
        end else begin
            data_q <= {data_q[DATA_W-2:0], ctrl_q[23]};
        end
    end

    // ---- the input re-rank (the P25/P35 harness class) ----------------------
    // dont_merge is LOAD-BEARING: rank bit i and chain bit i+1 share the same
    // D-input, so without it the fitter merges the rank back into the chain
    // and the DUTs launch from mid-chain flops.
    (* dont_merge *) logic [2*BUNDLE_W-1:0] bundle_r_q;
    (* dont_merge *) logic [DATA_W-1:0]     data_r_q;
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            bundle_r_q <= '0;
            data_r_q   <= '0;
        end else begin
            bundle_r_q <= bundle_q;
            data_r_q   <= data_q;
        end
    end

    // ---- DUT 1: the multiply unit ------------------------------------------
    logic                 m_fx_valid_q;
    logic [WARP_W-1:0]    m_fx_warp_q;
    logic [DEST_W-1:0]    m_fx_dest_q;
    logic [LANES-1:0]     m_fx_mask_q;
    logic [OPERAND_W-1:0] m_fx_data_q;
    logic                 m_fxs_valid_q;
    logic [WARP_W-1:0]    m_fxs_warp_q;
    logic [DEST_W-1:0]    m_fxs_dest_q;
    logic [LANES-1:0]     m_fxs_mask_q;
    logic [OPERAND_W-1:0] m_fxs_data_q;

    multiply_unit u_mul (
        .clk         (clk),
        .rst_n       (rst_n),
        .dp_valid_q  (m_v_q),
        .dp_bundle_q (dispatch_pkg::dispatch_bundle_t'(
                          bundle_r_q[B_MUL +: BUNDLE_W])),
        .dp_rs1_q    (data_r_q[D_MRS1 +: OPERAND_W]),
        .dp_rs2_q    (data_r_q[D_MRS2 +: OPERAND_W]),
        .fx_valid_q  (m_fx_valid_q),
        .fx_warp_q   (m_fx_warp_q),
        .fx_dest_q   (m_fx_dest_q),
        .fx_mask_q   (m_fx_mask_q),
        .fx_data_q   (m_fx_data_q),
        .fxs_valid_q (m_fxs_valid_q),
        .fxs_warp_q  (m_fxs_warp_q),
        .fxs_dest_q  (m_fxs_dest_q),
        .fxs_mask_q  (m_fxs_mask_q),
        .fxs_data_q  (m_fxs_data_q),
        .wb_stall_q  (m_stall_q)
    );

    // ---- DUT 2: the SFU unit ------------------------------------------------
    logic                 s_fx_valid_q;
    logic [WARP_W-1:0]    s_fx_warp_q;
    logic [DEST_W-1:0]    s_fx_dest_q;
    logic [LANES-1:0]     s_fx_mask_q;
    logic [OPERAND_W-1:0] s_fx_data_q;
    logic                 s_fxs_valid_q;
    logic [WARP_W-1:0]    s_fxs_warp_q;
    logic [DEST_W-1:0]    s_fxs_dest_q;
    logic [LANES-1:0]     s_fxs_mask_q;
    logic [OPERAND_W-1:0] s_fxs_data_q;

    sfu_unit u_sfu (
        .clk         (clk),
        .rst_n       (rst_n),
        .dp_valid_q  (s_v_q),
        .dp_bundle_q (dispatch_pkg::dispatch_bundle_t'(
                          bundle_r_q[B_SFU +: BUNDLE_W])),
        .dp_rs1_q    (data_r_q[D_SRS1 +: OPERAND_W]),
        .dp_rs2_q    (data_r_q[D_SRS2 +: OPERAND_W]),
        .tl_wen      (tl_wen_q),
        .tl_addr     (data_r_q[D_TLA +: LD_ADDR_W]),
        .tl_data     (data_r_q[D_TLD +: WORD_W]),
        .fx_valid_q  (s_fx_valid_q),
        .fx_warp_q   (s_fx_warp_q),
        .fx_dest_q   (s_fx_dest_q),
        .fx_mask_q   (s_fx_mask_q),
        .fx_data_q   (s_fx_data_q),
        .fxs_valid_q (s_fxs_valid_q),
        .fxs_warp_q  (s_fxs_warp_q),
        .fxs_dest_q  (s_fxs_dest_q),
        .fxs_mask_q  (s_fxs_mask_q),
        .fxs_data_q  (s_fxs_data_q),
        .wb_stall_q  (s_stall_q)
    );

    // ---- DUT 3: the tensor array -------------------------------------------
    logic                 out_row_valid_q;
    logic [3:0]           out_row_idx_q;
    logic                 out_row_last_q;
    logic [OUT_ROW_W-1:0] out_row_data_q;

    tensor_array u_array (
        .clk             (clk),
        .rst_n           (rst_n),
        .w_row_valid_q   (w_v_q),
        .w_row_data_q    (data_r_q[D_WROW +: ROW_W]),
        .a_row_valid_q   (a_v_q),
        .a_row_data_q    (data_r_q[D_AROW +: ROW_W]),
        .out_row_valid_q (out_row_valid_q),
        .out_row_idx_q   (out_row_idx_q),
        .out_row_last_q  (out_row_last_q),
        .out_row_data_q  (out_row_data_q),
        .stall           (t_stall_q)
    );

    // ---- output capture rank + fold ----------------------------------------
    localparam int unsigned FX_CAP_W = 1 + WARP_W + DEST_W + LANES + OPERAND_W;
    localparam int unsigned CAP_W    = 4 * FX_CAP_W + 1 + 4 + 1 + OUT_ROW_W;
    logic [CAP_W-1:0] out_cap_q;
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            out_cap_q <= '0;
        end else begin
            out_cap_q <= {m_fx_valid_q, m_fx_warp_q, m_fx_dest_q, m_fx_mask_q,
                          m_fx_data_q,
                          m_fxs_valid_q, m_fxs_warp_q, m_fxs_dest_q,
                          m_fxs_mask_q, m_fxs_data_q,
                          s_fx_valid_q, s_fx_warp_q, s_fx_dest_q, s_fx_mask_q,
                          s_fx_data_q,
                          s_fxs_valid_q, s_fxs_warp_q, s_fxs_dest_q,
                          s_fxs_mask_q, s_fxs_data_q,
                          out_row_valid_q, out_row_idx_q, out_row_last_q,
                          out_row_data_q};
        end
    end

    // 16 parts, not P37's 8: the capture rank carries a third DUT face, and
    // 16 keeps each part's XOR tree in the same width class P37 folded.
    localparam int unsigned FOLD_PARTS  = 16;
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
