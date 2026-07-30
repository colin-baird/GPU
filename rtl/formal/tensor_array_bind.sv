// Attaches tensor_array_sva to every tensor_array instance. TB/formal-only:
// added to the Verilated TB sources (and future SymbiYosys file lists),
// never to a synthesis file list.
bind tensor_array tensor_array_sva u_tensor_array_sva (
    .clk            (clk),
    .rst_n          (rst_n),
    .stall          (stall),
    .w_row_valid_q  (w_row_valid_q),
    .a_row_valid_q  (a_row_valid_q),
    .w_cnt_q        (w_cnt_q),
    .a_cnt_q        (a_cnt_q),
    .w_row_en       (w_row_en),
    .out_row_valid_q(out_row_valid_q),
    .out_row_idx_q  (out_row_idx_q),
    .out_row_last_q (out_row_last_q),
    .out_row_data_q (out_row_data_q)
);
