// tensor_array — the tensor core's datapath: DIM dot-product units (tensor_dpu), one per output
// column, on a broadcast activation row and a weight tile committed once per tile.
//
// Spec: §2.2, §4.6.1, §4.7.
// Sim mirror: execute_tmma_tile() for the values; TensorUnit::array_latency() for the latency.
// Latency: tensor_pkg::TENSOR_ARRAY_LAT = IN_STAGE + MAC_PIPE + SUM_PIPE port to output flops.
//
// Ports:
//   a_row_*  REGISTERED forward: runs of exactly DIM consecutive beats, rows of A in order,
//     byte k of beat i = A[i][k]; runs may abut, never overlap. a_row_slot_q is constant
//     across a run and names the staging pair slot holding the tile's weights.
//   w_plane_q  REGISTERED forward: plane s at [s*PLANE_W +: PLANE_W], row k of a plane at
//     [k*ROW_BITS +: ROW_BITS], byte j of row k = B[k][j]. Slot a_row_slot_q's plane is read
//     on the run's weight-commit cycle only and may hold anything on every other cycle.
//   out_row_*  REGISTERED forward: row i of C = A·B, lane j at [PSUM_W*j +: PSUM_W],
//     TENSOR_ARRAY_LAT cycles after row i's beat is presented; held across a frozen cycle.
//   stall  REGISTERED backward freeze (§4.7), high on the frozen cycle, DIM identical replicas:
//     bit j gates tensor_dpu j, bit 0 also every other register here.
//
// Invariants:
//   1. Commit alignment: a run's weight commit (input-stage row-0 marker) enables every weight
//      register on the edge that captures row 0 into the activation registers, whether the run
//      abuts the last one, follows a gap, or the commit cycle is frozen (both hold together).
//   2. One weight register per tap suffices: tile n's row DIM-1 is captured with tile n's
//      weights one edge before tile n+1's commit replaces them.
//   3. Every lane fits TENSOR_ARRAY_PSUM_W signed bits (tensor_pkg derives the bound).
//   4. All no-reset datapath here and in tensor_dpu is qualified by vld_pipe_q.
//   5. DIM is a power of two (the beat counter wraps at DIM); 2 <= SLOTS; A_IN_REPL divides DIM.
module tensor_array #(
    parameter int unsigned SLOTS     = tensor_pkg::TENSOR_STAGE_PAIR_SLOTS,
    parameter int unsigned A_IN_REPL = 4
) (
    input  logic                                             clk,
    input  logic                                             rst_n,

    // Activation beats and the tile's slot (REGISTERED forward).
    input  logic                                             a_row_valid_q,
    input  logic [tensor_pkg::TENSOR_ROW_BITS-1:0]           a_row_data_q,
    input  logic [$clog2(SLOTS)-1:0]                         a_row_slot_q,

    // Weight planes, one per slot (REGISTERED forward).
    input  logic [SLOTS*tensor_pkg::TENSOR_ARRAY_DIM*tensor_pkg::TENSOR_ROW_BITS-1:0] w_plane_q,

    // Output rows (REGISTERED forward): one row of DIM signed PSUM_W-bit lanes per cycle.
    output logic                                             out_row_valid_q,
    output logic [$clog2(tensor_pkg::TENSOR_ARRAY_DIM)-1:0]  out_row_idx_q,
    output logic                                             out_row_last_q,
    output logic [tensor_pkg::TENSOR_ARRAY_OUT_ROW_BITS-1:0] out_row_data_q,

    // Global freeze (REGISTERED backward), high on the frozen cycle; one replica per DPU.
    input  logic [tensor_pkg::TENSOR_ARRAY_DIM-1:0]          stall
);

    localparam int DIM      = tensor_pkg::TENSOR_ARRAY_DIM;
    localparam int ACT_W    = tensor_pkg::TENSOR_ACT_W;
    localparam int ROW_W    = tensor_pkg::TENSOR_ROW_BITS;
    localparam int PSUM_W   = tensor_pkg::TENSOR_ARRAY_PSUM_W;
    localparam int LAT      = tensor_pkg::TENSOR_ARRAY_LAT;
    localparam int PLANE_W  = DIM * ROW_W;
    localparam int SLOT_W   = $clog2(SLOTS);
    localparam int CNT_W    = $clog2(DIM);
    localparam int BANK_SPAN = DIM / A_IN_REPL;
    localparam logic [CNT_W-1:0] CNT_ONE  = CNT_W'(1);
    localparam logic [CNT_W-1:0] CNT_LAST = CNT_W'(DIM - 1);

    // Elaboration guard: invariant 5, and LAT's IN_STAGE 1 / MAC_PIPE 3 match the built ranks.
    localparam int BAD_SHAPE = (DIM < 2 || (1 << CNT_W) != DIM || SLOTS < 2 || A_IN_REPL < 1
                                || (BANK_SPAN * A_IN_REPL) != DIM
                                || tensor_pkg::TENSOR_ARRAY_IN_STAGE != 1
                                || tensor_pkg::TENSOR_MAC_PIPE != 3) ? 1 : 0;
    generate
    if (BAD_SHAPE != 0) begin : g_shape_guard
        tensor_array_needs_pow2_dim_dividing_repl_one_in_stage_three_mac_regs u_static_assert ();
    end
    endgenerate

    // The array's own ranks take replica 0; DPU j takes replica j.
    logic tick_en;
    assign tick_en = !stall[0];

    // ---- port-side beat counter: the index of the beat on the port ------------
    logic [CNT_W-1:0] cnt_q;
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            cnt_q <= '0;
        end else if (tick_en && a_row_valid_q) begin
            cnt_q <= cnt_q + CNT_ONE;
        end
    end

    // ---- input stage (cycle +1) -----------------------------------------------
    // Per-DPU replicas of the weight commit (the row-0 marker) and the slot select: each
    // drives one DPU's slot mux and DIM weight-register enables.
    (* dont_touch = "yes" *) logic [DIM-1:0] commit_q;
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            commit_q <= '0;
        end else if (tick_en) begin
            commit_q <= {DIM{a_row_valid_q && (cnt_q == '0)}};
        end
    end

    // no-reset: slot_q is read only through commit_q (reset above).
    (* dont_touch = "yes" *) logic [DIM*SLOT_W-1:0] slot_q;
    always_ff @(posedge clk) begin
        if (tick_en && a_row_valid_q) begin
            slot_q <= {DIM{a_row_slot_q}};
        end
    end

    // Activation banks: A_IN_REPL replicas, each feeding DIM / A_IN_REPL DPUs.
    // no-reset: products are qualified by vld_pipe_q.
    (* dont_touch = "yes" *) logic [A_IN_REPL*ROW_W-1:0] a_in_q;
    always_ff @(posedge clk) begin
        if (tick_en && a_row_valid_q) begin
            a_in_q <= {A_IN_REPL{a_row_data_q}};
        end
    end

    // ---- DIM dot-product units behind their slot selects ----------------------
    genvar gj;
    genvar gk;
    genvar gs;
    generate
    for (gj = 0; gj < DIM; gj++) begin : g_dpu
        localparam int BANK = gj / BANK_SPAN;

        // Slot select: column gj of the committed slot's plane, combinational into the
        // multipliers' weight registers.
        logic [SLOT_W-1:0]      slot;
        logic [SLOTS-1:0]       slot_hit;
        logic [SLOTS*ROW_W-1:0] w_col_s;
        logic [ROW_W-1:0]       w_col;
        assign slot = slot_q[gj*SLOT_W +: SLOT_W];

        for (gs = 0; gs < SLOTS; gs++) begin : g_slot
            localparam int                SI   = gs;
            localparam logic [SLOT_W-1:0] SIDX = SI[SLOT_W-1:0];
            assign slot_hit[gs] = (slot == SIDX);
            for (gk = 0; gk < DIM; gk++) begin : g_row
                assign w_col_s[gs*ROW_W + gk*ACT_W +: ACT_W] =
                    w_plane_q[gs*PLANE_W + gk*ROW_W + gj*ACT_W +: ACT_W];
            end
        end

        always_comb begin
            w_col = '0;
            for (int unsigned s = 0; s < SLOTS; s++) begin
                w_col = w_col | ({ROW_W{slot_hit[s]}} & w_col_s[s*ROW_W +: ROW_W]);
            end
        end

        logic signed [PSUM_W-1:0] sum;
        tensor_dpu u_dpu (
            .clk     (clk),
            .tick_en (!stall[gj]),
            .w_commit(commit_q[gj]),
            .a_row   (a_in_q[BANK*ROW_W +: ROW_W]),
            .w_col   (w_col),
            .sum_q   (sum)
        );
        assign out_row_data_q[gj*PSUM_W +: PSUM_W] = sum;
    end
    endgenerate

    // ---- valid and row-index pipes --------------------------------------------
    // Reset-qualified valid pipeline, THE qualifier for every no-reset datapath register in
    // this unit and in tensor_dpu; bit 0 is the input-stage valid.
    logic [LAT-1:0] vld_pipe_q;
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            vld_pipe_q <= '0;
        end else if (tick_en) begin
            vld_pipe_q <= {vld_pipe_q[LAT-2:0], a_row_valid_q};
        end
    end
    assign out_row_valid_q = vld_pipe_q[LAT-1];

    // Row index and last flag ride a matching pipe (no-reset: qualified by out_row_valid_q).
    logic [CNT_W:0] meta_out;
    pipe_delay #(
        .WIDTH(CNT_W + 1),
        .DEPTH(LAT)
    ) u_meta (
        .clk(clk),
        .en (tick_en),
        .d  ({(cnt_q == CNT_LAST), cnt_q}),
        .q  (meta_out)
    );
    assign out_row_idx_q  = meta_out[CNT_W-1:0];
    assign out_row_last_q = meta_out[CNT_W];

endmodule
