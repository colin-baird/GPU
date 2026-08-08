// Attaches mem_bus_wrapper_sva to every mem_bus_wrapper instance — the unit's
// own TB build and, through lsu_mem_cluster, the composed transport's. TB/
// formal-only: added to the Verilated TB sources (and future SymbiYosys file
// lists), never to a synthesis file list.
bind mem_bus_wrapper mem_bus_wrapper_sva u_mem_bus_wrapper_sva (
    .clk               (clk),
    .rst_n             (rst_n),
    .req_valid_q       (req_valid_q),
    .req_write_q       (req_write_q),
    .req_addr_q        (req_addr_q),
    .req_id_q          (req_id_q),
    .req_wdata_q       (req_wdata_q),
    .req_wbe_q         (req_wbe_q),
    .req_stall         (req_stall),
    .wr_beat_taken     (wr_beat_taken),
    .resp_beat_valid_q (resp_beat_valid_q),
    .resp_id_q         (resp_id_q),
    .resp_beat_idx_q   (resp_beat_idx_q),
    .avl_read          (avl_read),
    .avl_write         (avl_write),
    .avl_address       (avl_address),
    .avl_burstcount    (avl_burstcount),
    .avl_writedata     (avl_writedata),
    .avl_byteenable    (avl_byteenable),
    .avl_waitrequest   (avl_waitrequest),
    .avl_readdatavalid (avl_readdatavalid)
);
