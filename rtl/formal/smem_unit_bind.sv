// Attaches smem_unit_sva to every smem_unit instance. TB/formal-only: added to
// the Verilated TB sources (and future SymbiYosys file lists), never to a
// synthesis file list.
//
// Six of the connections below reach INTERNAL signals rather than ports. That
// is deliberate and is documented in the checker's header: the port-mux
// exclusivity claim and the drain's termination proof are about structure the
// boundary does not expose. A rename inside the unit breaks this bind at
// elaboration, which is the loud failure the coupling is worth.
bind smem_unit smem_unit_sva u_smem_unit_sva (
    .clk                   (clk),
    .rst_n                 (rst_n),

    .fifo_push             (fifo_push),
    .fifo_entry            (fifo_entry),
    .fifo_full_q           (fifo_full_q),
    .fifo_size_q           (fifo_size_q),

    .wb_valid_q            (wb_valid_q),
    .wb_warp_q             (wb_warp_q),
    .wb_dest_q             (wb_dest_q),
    .wb_data_q             (wb_data_q),
    .wb_take               (wb_take),

    .strm_rd_en            (strm_rd_en),
    .strm_owned_q          (strm_owned_q),
    .strm_acquire          (strm_acquire),
    .strm_port_busy_q      (strm_port_busy_q),

    .eng_wr_en             (eng_wr_en),
    .eng_owned_q           (eng_owned_q),
    .eng_acquire           (eng_acquire),
    .eng_wr_port_busy_q    (eng_wr_port_busy_q),

    .store_path_quiescent_q(store_path_quiescent_q),

    .fifo_head_valid_q     (fifo_head_valid_q),
    .fifo_pop              (fifo_pop),
    .busy_q                (busy_q),
    .pend_is_load_q        (pend_is_load_q),
    .pend_word_q           (pend_word_q),
    .residual_q            (residual_q),
    .serve                 (serve),
    .drain_rd_en           (drain_rd_en),
    .drain_wr_en           (drain_wr_en)
);
