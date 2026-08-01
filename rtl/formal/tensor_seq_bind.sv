// Attaches tensor_seq_sva to every tensor_seq instance. TB/formal-only: added
// to the Verilated TB sources (and future SymbiYosys file lists), never to a
// synthesis file list. The parameters resolve in the bound instance's scope, so
// one bind covers every parameterization in a multi-model TB build.
bind tensor_seq tensor_seq_sva #(
    .SLOTS(SLOTS),
    .DIM  (DIM)
) u_tensor_seq_sva (
    .clk            (clk),
    .rst_n          (rst_n),
    .str_valid      (str_valid),
    .str_cmd        (str_cmd),
    .str_w_slot     (str_w_slot),
    .str_a_slot     (str_a_slot),
    .str_ready_next3(str_ready_next3),
    .smem_owned_q   (smem_owned_q),
    .w_rd_valid_q   (w_rd_valid_q),
    .a_rd_valid_q   (a_rd_valid_q),
    .w_rd_en        (w_rd_en),
    .w_rd_slot      (w_rd_slot),
    .w_rd_row       (w_rd_row),
    .a_rd_en        (a_rd_en),
    .a_rd_slot      (a_rd_slot),
    .a_rd_row       (a_rd_row),
    .w_row_valid_q  (w_row_valid_q),
    .a_row_valid_q  (a_row_valid_q),
    .desc_valid_q   (desc_valid_q),
    .desc_op_q      (desc_op_q),
    .desc_warp_q    (desc_warp_q),
    .desc_row_q     (desc_row_q),
    .desc_hi_q      (desc_hi_q),
    .desc_done_q    (desc_done_q),
    .str_take       (str_take),
    .stall          (stall)
);
