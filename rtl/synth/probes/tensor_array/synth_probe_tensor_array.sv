// synth_probe_tensor_array — standalone fit top for tensor_array at its default shape
// (SLOTS 2, one activation bank, DIM 16 from tensor_pkg), in the shared measurement idiom.
//
// Questions (rtl/synth/vivado/README.md, the tensor_array probe row): the DSP count, whether
// every multiplier register packs into its DSP48E2, the adder trees' LUT cost, any LUTRAM or
// SRL the design never asked for, and which path family leads at the gate period.
//
// Harness shape:
//   - Every DUT input is a flop output. A 512-bit reset shift chain supplies distinct bits;
//     a small control chain supplies the levels.
//   - The weight planes are a register rank standing in for the staging buffer's weight
//     stores: each 128-bit row of each slot is loaded from the chain under a rotating
//     one-hot row enable, so plane -> slot select -> DSP weight register is a real
//     register-to-register path and no plane bit is constant or shared.
//   - `stall` is a replica bank of flops driven as a storm, so the clock-enable cones stay
//     live and no single driver carries the array's fan-out.
//   - The registered outputs land in a direct capture rank (one flop per bit, no logic),
//     then a pipelined fold of partial XORs drives the single output pin.
//
// Synthesis-only: never simulated, never part of the SM. Assertions live in
// rtl/synth/vivado/tensor_array/expected.json.
module synth_probe_tensor_array (
    input  logic clk,
    input  logic rst_n,
    input  logic din,
    output logic dout
);

    localparam int DIM     = tensor_pkg::TENSOR_ARRAY_DIM;          // 16
    localparam int SLOTS   = tensor_pkg::TENSOR_STAGE_PAIR_SLOTS;   // 2
    localparam int ROW_W   = tensor_pkg::TENSOR_ROW_BITS;           // 128
    localparam int OUT_W   = tensor_pkg::TENSOR_ARRAY_OUT_ROW_BITS; // 320
    localparam int SLOT_W  = $clog2(SLOTS);
    localparam int CNT_W   = $clog2(DIM);
    localparam int CHAIN_W = 4 * ROW_W;                              // 512
    localparam int NROWS   = SLOTS * DIM;                            // plane rows, 32
    localparam int CAP_W   = 1 + CNT_W + 1 + OUT_W;
    localparam int PARTS   = 12;
    localparam int PART_W  = (CAP_W + PARTS - 1) / PARTS;

    // ---- stimulus ---------------------------------------------------------
    logic [CHAIN_W-1:0] data_q;
    logic [3:0]         ctrl_q;
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            data_q <= '0;
            ctrl_q <= '0;
        end else begin
            data_q <= {data_q[CHAIN_W-2:0], din};
            ctrl_q <= {ctrl_q[2:0], data_q[CHAIN_W-1] ^ din};
        end
    end

    // Registered decode: the activation beat, its valid and slot, the plane row pointer and
    // the stall replica bank.
    logic                    a_valid_q;
    logic [ROW_W-1:0]        a_data_q;
    logic [SLOT_W-1:0]       a_slot_q;
    logic [NROWS-1:0]        row_ptr_q;
    (* dont_touch = "yes" *) logic [DIM-1:0] stall_q;
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            a_valid_q <= 1'b0;
            a_data_q  <= '0;
            a_slot_q  <= '0;
            row_ptr_q <= {{(NROWS-1){1'b0}}, 1'b1};
            stall_q   <= '0;
        end else begin
            a_valid_q <= ctrl_q[0];
            a_data_q  <= data_q[ROW_W-1:0];
            a_slot_q  <= data_q[ROW_W +: SLOT_W];
            if (ctrl_q[1]) begin
                row_ptr_q <= {row_ptr_q[NROWS-2:0], row_ptr_q[NROWS-1]};
            end
            stall_q   <= {DIM{ctrl_q[2] || (data_q[11] && data_q[23])}};
        end
    end

    // The staging stand-in: row r loads chain quarter r % 4 when the pointer selects it.
    logic [NROWS*ROW_W-1:0] plane_q;
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            plane_q <= '0;
        end else begin
            for (int unsigned r = 0; r < NROWS; r++) begin
                if (row_ptr_q[r] && ctrl_q[3]) begin
                    plane_q[r*ROW_W +: ROW_W] <= data_q[(r % 4)*ROW_W +: ROW_W];
                end
            end
        end
    end

    // ---- DUT --------------------------------------------------------------
    logic             out_valid_q;
    logic [CNT_W-1:0] out_idx_q;
    logic             out_last_q;
    logic [OUT_W-1:0] out_data_q;

    tensor_array #(
        .SLOTS    (SLOTS),
        .A_IN_REPL(1)
    ) u_array (
        .clk            (clk),
        .rst_n          (rst_n),
        .a_row_valid_q  (a_valid_q),
        .a_row_data_q   (a_data_q),
        .a_row_slot_q   (a_slot_q),
        .w_plane_q      (plane_q),
        .out_row_valid_q(out_valid_q),
        .out_row_idx_q  (out_idx_q),
        .out_row_last_q (out_last_q),
        .out_row_data_q (out_data_q),
        .stall          (stall_q)
    );

    // ---- output capture + fold --------------------------------------------
    logic [PARTS*PART_W-1:0] cap_q;
    logic [PARTS-1:0]        fold_q;
    logic                    fold_stall_q;
    logic                    dout_q;
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            cap_q        <= '0;
            fold_q       <= '0;
            fold_stall_q <= 1'b0;
            dout_q       <= 1'b0;
        end else begin
            cap_q        <= {{(PARTS*PART_W-CAP_W){1'b0}},
                             out_valid_q, out_idx_q, out_last_q, out_data_q};
            for (int unsigned k = 0; k < PARTS; k++) begin
                fold_q[k] <= ^cap_q[k*PART_W +: PART_W];
            end
            // Every stall replica is folded in, so no replica is trimmable.
            fold_stall_q <= ^stall_q;
            dout_q       <= (^fold_q) ^ fold_stall_q;
        end
    end

    assign dout = dout_q;

endmodule
