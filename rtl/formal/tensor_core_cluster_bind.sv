// Attaches tensor_core_cluster_sva to every tensor_core_cluster instance. TB/formal-only:
// added to the Verilated TB sources (and future SymbiYosys file lists), never to a synthesis
// file list. Every port but clk, rst_n and stall is an internal net: the cluster's own edge
// nets by name, and tensor_array's and tensor_stage's internals by hierarchical reference
// (rtl/formal/tensor_core_cluster_sva.sv lists them).
bind tensor_core_cluster tensor_core_cluster_sva #(
    .SLOTS        (SLOTS),
    .TC_STALL_REPL(TC_STALL_REPL)
) u_tensor_core_cluster_sva (
    .clk                (clk),
    .rst_n              (rst_n),
    .stall              (stall),
    .str_valid          (str_valid),
    .str_take           (str_take),
    .str_op             (str_cmd.op),
    .str_slot           (str_slot),
    .arr_a_row_valid    (u_array.a_row_valid_q),
    .arr_a_row_slot     (u_array.a_row_slot_q),
    .arr_cnt_q          (u_array.cnt_q),
    .arr_commit_q       (u_array.commit_q),
    .arr_slot_q         (u_array.slot_q),
    .arr_out_valid      (u_array.out_row_valid_q),
    .arr_out_last       (u_array.out_row_last_q),
    .stg_fill_decide    (u_stage.fill_decide),
    .stg_w_alloc_q      (u_stage.w_alloc_q),
    .stg_fill_wr_valid_q(u_stage.fill_wr_valid_q),
    .stg_fill_wr_is_a_q (u_stage.fill_wr_is_a_q),
    .stg_fill_wr_slot_q (u_stage.fill_wr_slot_q),
    .stg_slot_busy_q    (u_stage.slot_busy_q),
    .acc_valid_q        (acc_valid_q),
    .acc_last_q         (acc_last_q),
    .ovw_valid_q        (ovw_valid_q),
    .ovw_zero_q         (ovw_zero_q),
    .burst_data_valid_q (burst_data_valid_q)
);
