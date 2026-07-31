// Attaches tensor_drain_sva to every tensor_drain instance. TB/formal-only:
// added to the Verilated TB sources (and future SymbiYosys file lists), never to
// a synthesis file list. The parameters resolve in the bound instance's scope,
// so one bind covers every parameterization in a multi-model TB build.
bind tensor_drain tensor_drain_sva #(
    .DIM       (DIM),
    .DESC_DEPTH(DESC_DEPTH)
) u_tensor_drain_sva (
    .clk                 (clk),
    .rst_n               (rst_n),
    .desc_valid_q        (desc_valid_q),
    .desc_op_q           (desc_op_q),
    .desc_row_q          (desc_row_q),
    .desc_hi_q           (desc_hi_q),
    .desc_done_q         (desc_done_q),
    .acc_valid_q         (acc_valid_q),
    .acc_row_q           (acc_row_q),
    .acc_half_q          (acc_half_q),
    .acc_last_q          (acc_last_q),
    .ovw_valid_q         (ovw_valid_q),
    .ovw_row_q           (ovw_row_q),
    .ovw_zero_q          (ovw_zero_q),
    .head_done_q         (head_done_q),
    .drain_parity_valid_q(drain_parity_valid_q),
    .drain_parity_q      (drain_parity_q),
    .stall               (stall)
);
