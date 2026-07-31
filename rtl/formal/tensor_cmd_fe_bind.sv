// Attaches tensor_cmd_fe_sva to every tensor_cmd_fe instance. TB/formal-only:
// added to the Verilated TB sources (and future SymbiYosys file lists), never
// to a synthesis file list. DEPTH/INFLIGHT_DEPTH resolve in the bound
// instance's scope, so one bind covers every parameterization in a multi-model
// TB build.
bind tensor_cmd_fe tensor_cmd_fe_sva #(
    .DEPTH         (DEPTH),
    .INFLIGHT_DEPTH(INFLIGHT_DEPTH)
) u_tensor_cmd_fe_sva (
    .clk            (clk),
    .rst_n          (rst_n),
    .disp_valid_q   (disp_valid_q),
    .disp_cmd_q     (disp_cmd_q),
    .head_done_q    (head_done_q),
    .seq_take       (seq_take),
    .stall          (stall),
    .seq_valid_q    (seq_valid_q),
    .seq_cmd_q      (seq_cmd_q),
    .inflight_full_q(inflight_full_q),
    .head_valid_q   (head_valid_q),
    .head_cmd_q     (head_cmd_q),
    .full_q         (full_q),
    .size_q         (size_q),
    .pushes_q       (pushes_q),
    .comp_valid     (comp_valid),
    .comp_warp      (comp_warp),
    .comp_op        (comp_op)
);
