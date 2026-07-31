// Attaches fifo_reg_sva to every fifo_reg instance. TB/formal-only: added to
// the Verilated TB sources (and future SymbiYosys file lists), never to a
// synthesis file list. WIDTH/DEPTH resolve in the bound instance's scope, so
// one bind covers every parameterization in a multi-model TB build.
//
// entry_q[1] is the slot behind the head; DEPTH >= 4 by contract, so it always
// exists.
bind fifo_reg fifo_reg_sva #(
    .WIDTH(WIDTH),
    .DEPTH(DEPTH)
) u_fifo_reg_sva (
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
    .next_entry  (entry_q[1])
);
