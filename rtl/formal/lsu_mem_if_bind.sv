// Attaches lsu_mem_if_sva to every lsu_mem_if instance — in practice the one
// inside lsu_mem_cluster, which is the composed DUT. TB/formal-only: added to
// the Verilated TB sources (and future SymbiYosys file lists), never to a
// synthesis file list.
bind lsu_mem_if lsu_mem_if_sva u_lsu_mem_if_sva (
    .clk               (clk),
    .rst_n             (rst_n),
    .rd_req_valid_q    (rd_req_valid_q),
    .rd_req_addr_q     (rd_req_addr_q),
    .rd_req_id_q       (rd_req_id_q),
    .rd_slot_staged    (rd_slot_staged),
    .wr_req_valid_q    (wr_req_valid_q),
    .wr_req_addr_q     (wr_req_addr_q),
    .wr_req_data_q     (wr_req_data_q),
    .wr_req_be_q       (wr_req_be_q),
    .wr_req_stall      (wr_req_stall),
    .rd_resp_valid_q   (rd_resp_valid_q),
    .rd_resp_id_q      (rd_resp_id_q),
    .rd_resp_addr_q    (rd_resp_addr_q),
    .rd_resp_pop       (rd_resp_pop),
    .fill_beat_valid_q (fill_beat_valid_q),
    .fill_beat_id_q    (fill_beat_id_q),
    .fill_beat_idx_q   (fill_beat_idx_q),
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
    .resp_beat_idx_q   (resp_beat_idx_q)
);
