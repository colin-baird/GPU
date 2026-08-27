// Attaches fetch_unit_sva to every fetch_unit instance. TB/formal-only: added
// to the Verilated L1 TB sources (and future SymbiYosys file lists), never to
// a synthesis file list.
//
// Not added to the lockstep build. That harness drives the DUT off-contract on
// purpose when its mutation arms run, and a bound checker would abort the
// process instead of letting the comparator report the divergence it exists to
// report — the same division the tensor lockstep arms already keep.
bind fetch_unit fetch_unit_sva #(
    .IB_DEPTH  (IB_DEPTH),
    .IMEM_WORDS(IMEM_WORDS)
) u_fetch_unit_sva (
    .clk              (clk),
    .rst_n            (rst_n),
    .lch_valid        (lch_valid),
    .lch_pc           (lch_pc),
    .lch_warps        (lch_warps),
    .deact_oh_q       (deact_oh_q),
    .rdr_valid_q      (rdr_valid_q),
    .rdr_oh_q         (rdr_oh_q),
    .rdr_tgt_q        (rdr_tgt_q),
    .kill_oh_q        (kill_oh_q),
    .rdz_clear        (rdz_clear),
    .busy_q           (busy_q),
    .dq_oh_q          (dq_oh_q),
    .pend_oh_q        (pend_oh_q),
    .occ_q            (occ_q),
    .hd_pop           (hd_pop),
    .fd_valid_q       (fd_valid_q),
    .fd_oh_q          (fd_oh_q),
    .fd_warp_q        (fd_warp_q),
    .fd_pc_q          (fd_pc_q),
    .fd_live          (fd_live),
    .im_ren           (im_ren),
    .im_raddr         (im_raddr),
    .im_rdata_q       (im_rdata_q),
    .active_q         (active_q),
    .all_inactive     (all_inactive),
    .skip_backpressure(skip_backpressure),
    .skip_all_full    (skip_all_full),
    .arr_taken        (arr_taken),
    .arr_next_pc      (arr_next_pc),
    .rr_q             (rr_q),
    .prio_q           (prio_q),
    .sel_oh           (sel_oh),
    .elig_q           (elig_q)
);
