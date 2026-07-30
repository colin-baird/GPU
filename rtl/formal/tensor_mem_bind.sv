// Attaches tensor_mem_sva to every tensor_mem instance. TB/formal-only: added
// to the Verilated TB sources (and future SymbiYosys file lists), never to a
// synthesis file list. The slice port masks are flattened per row parity here
// so the checker needs no unpacked ports.
bind tensor_mem tensor_mem_sva u_tensor_mem_sva (
    .clk               (clk),
    .rst_n             (rst_n),
    .stall             (stall),
    .acc_valid_q       (acc_valid_q),
    .acc_row_q         (acc_row_q),
    .acc_half_q        (acc_half_q),
    .acc_last_q        (acc_last_q),
    .acc_data_q        (acc_data_q),
    .ovw_valid_q       (ovw_valid_q),
    .ovw_row_q         (ovw_row_q),
    .ovw_data_q        (ovw_data_q),
    .rd_valid_q        (rd_valid_q),
    .rd_row_q          (rd_row_q),
    .zero_start        (zero_start),
    .rd_data_valid_q   (rd_data_valid_q),
    .rd_data_q         (rd_data_q),
    .acc_commit_valid_q(acc_commit_valid_q),
    .acc_commit_last_q (acc_commit_last_q),
    .ovw_commit_valid_q(ovw_commit_valid_q),
    .zero_busy_q       (zero_busy_q),
    .rd_stall          (rd_stall),
    .ren_p0            (ren_mask[0]),
    .ren_p1            (ren_mask[1]),
    .raddr_p0          (raddr_sel[0]),
    .raddr_p1          (raddr_sel[1]),
    .wen_p0            (wen_mask[0]),
    .wen_p1            (wen_mask[1]),
    .waddr_p0          (waddr_sel[0]),
    .waddr_p1          (waddr_sel[1])
);
