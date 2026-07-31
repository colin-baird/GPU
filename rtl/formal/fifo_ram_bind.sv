// Attaches fifo_ram_sva to every fifo_ram instance. TB/formal-only: added to
// the Verilated TB sources (and future SymbiYosys file lists), never to a
// synthesis file list. WIDTH/DEPTH resolve in the bound instance's scope, so
// one bind covers every parameterization in a multi-model TB build.
bind fifo_ram fifo_ram_sva #(
    .WIDTH(WIDTH),
    .DEPTH(DEPTH)
) u_fifo_ram_sva (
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
    .skid_valid_q(skid_valid_q),
    .skid_data_q (skid_data_q),
    .bus_valid_q (bus_valid_q),
    .ram_cnt_q   (ram_cnt_q),
    .wr_ptr_q    (wr_ptr_q),
    .rd_ptr_q    (rd_ptr_q),
    .ram_wr_fire (ram_wr_fire),
    .rd_issue    (rd_issue),
    .ram_rdata   (ram_rdata)
);
