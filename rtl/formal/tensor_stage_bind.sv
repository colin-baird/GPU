// Attaches tensor_stage_sva to every tensor_stage instance. TB/formal-only:
// added to the Verilated TB sources (and future SymbiYosys file lists), never
// to a synthesis file list. The parameters resolve in the bound instance's
// scope, so one bind covers every parameterization in a multi-model TB build.
bind tensor_stage tensor_stage_sva #(
    .SLOTS      (SLOTS),
    .DIM        (DIM),
    .BANKS      (BANKS),
    .ADMIT_DEPTH(ADMIT_DEPTH),
    .TS_STALL_REPL(TS_STALL_REPL)
) u_tensor_stage_sva (
    .clk               (clk),
    .rst_n             (rst_n),
    .seq_valid_q       (seq_valid_q),
    .seq_cmd_q         (seq_cmd_q),
    .inflight_full_q   (inflight_full_q),
    .str_valid         (str_valid),
    .str_cmd           (str_cmd),
    .str_w_slot        (str_w_slot),
    .str_a_slot        (str_a_slot),
    .str_uses_slot     (str_uses_slot),
    .str_ready         (str_ready),
    .str_ready_next3   (str_ready_next3),
    .w_rd_en           (w_rd_en),
    .w_rd_slot         (w_rd_slot),
    .w_rd_row          (w_rd_row),
    .a_rd_en           (a_rd_en),
    .a_rd_slot         (a_rd_slot),
    .a_rd_row          (a_rd_row),
    .w_rd_valid_q      (w_rd_valid_q),
    .a_rd_valid_q      (a_rd_valid_q),
    .smem_rd_en        (smem_rd_en),
    .smem_rd_addr      (smem_rd_addr),
    .burst_data_valid_q(burst_data_valid_q),
    .smem_req          (smem_req),
    .smem_owned_q      (smem_owned_q),
    .smem_port_busy_q  (smem_port_busy_q),
    .seq_take          (seq_take),
    .smem_acquire      (smem_acquire),
    .str_take          (str_take),
    .stall             (stall)
);
