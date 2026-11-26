// Attaches tensor_array_sva to every tensor_array instance. TB/formal-only:
// added to the Verilated TB sources (and future SymbiYosys file lists),
// never to a synthesis file list. commit_q, slot_q and cnt_q are the unit's
// internal registers (rtl/formal/tensor_array_sva.sv says why each is bound).
bind tensor_array tensor_array_sva #(
    .SLOTS(SLOTS)
) u_tensor_array_sva (
    .clk            (clk),
    .rst_n          (rst_n),
    .stall          (stall),
    .a_row_valid_q  (a_row_valid_q),
    .a_row_slot_q   (a_row_slot_q),
    .out_row_valid_q(out_row_valid_q),
    .out_row_idx_q  (out_row_idx_q),
    .out_row_last_q (out_row_last_q),
    .out_row_data_q (out_row_data_q),
    .commit_q       (commit_q),
    .slot_q         (slot_q),
    .cnt_q          (cnt_q)
);
