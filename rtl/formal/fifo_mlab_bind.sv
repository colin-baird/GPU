// Attaches fifo_mlab_sva to every fifo_mlab instance. TB/formal-only: added
// to the Verilated TB sources (and future SymbiYosys file lists), never to a
// synthesis file list. WIDTH/DEPTH resolve in the bound instance's scope, so
// one bind covers every parameterization in a multi-model TB build.
bind fifo_mlab fifo_mlab_sva #(
    .WIDTH(WIDTH),
    .DEPTH(DEPTH)
) u_fifo_mlab_sva (
    .clk         (clk),
    .rst_n       (rst_n),
    .push        (push),
    .push_data   (push_data),
    .pop         (pop),
    .stall       (stall),
    .head_valid_q(head_valid_q),
    .head_data_q (head_data_q),
    .full_q      (full_q),
    .size_q      (size_q),
    .pushes_q    (pushes_q),
    .push_fire   (push_fire),
    .pop_fire    (pop_fire),
    .wr_ptr_q    (wr_ptr_q),
    .rd_ptr_q    (rd_ptr_q),
    .cap_ptr     (cap_ptr),
    .bypass      (bypass),
    .ring_rdata  (ring_rdata),
    .size_d      (size_d)
);
