// Attaches mem_port_splitter_sva to every mem_port_splitter instance. TB/
// formal-only: added to the Verilated UNIT-TB sources (and future SymbiYosys
// file lists), never to a synthesis file list and never to the soc harness
// builds — the checker's reorder model is a per-instance shadow of every beat
// queue, which a whole-machine build has no reason to pay for.
//
// The five parameters resolve in the bound instance's scope, so one bind covers
// every parameterization in a multi-model TB build — the four-channel default
// and the degenerate single-channel elaboration alike.
bind mem_port_splitter mem_port_splitter_sva #(
    .NUM_CHANNELS       (NUM_CHANNELS),
    .CH_SEL_LSB         (CH_SEL_LSB),
    .TICKET_DEPTH       (TICKET_DEPTH),
    .RESP_FIFO_LINES    (RESP_FIFO_LINES),
    .MAX_OUTSTANDING_WR (MAX_OUTSTANDING_WR)
) u_mem_port_splitter_sva (
    .clk              (clk),
    .rst_n            (rst_n),
    .up_read          (up_read),
    .up_write         (up_write),
    .up_address       (up_address),
    .up_burstcount    (up_burstcount),
    .up_writedata     (up_writedata),
    .up_byteenable    (up_byteenable),
    .up_waitrequest   (up_waitrequest),
    .up_readdatavalid (up_readdatavalid),
    .up_readdata      (up_readdata),
    .ch_read          (ch_read),
    .ch_write         (ch_write),
    .ch_address       (ch_address),
    .ch_burstcount    (ch_burstcount),
    .ch_writedata     (ch_writedata),
    .ch_byteenable    (ch_byteenable),
    .ch_waitrequest   (ch_waitrequest),
    .ch_readdatavalid (ch_readdatavalid),
    .ch_readdata      (ch_readdata),
    .ch_wr_complete   (ch_wr_complete),
    .idle             (idle)
);
