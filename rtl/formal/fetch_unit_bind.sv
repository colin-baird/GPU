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
    .deact_valid_q    (deact_valid_q),
    .deact_warp_q     (deact_warp_q),
    .rdr_valid        (rdr_valid),
    .rdr_warp         (rdr_warp),
    .rdr_target       (rdr_target),
    .rdz_clear        (rdz_clear),
    .busy_q           (busy_q),
    .pend_oh_q        (pend_oh_q),
    .occ_q            (occ_q),
    .fd_valid_q       (fd_valid_q),
    .fd_warp_q        (fd_warp_q),
    .fd_pc_q          (fd_pc_q),
    .im_ren           (im_ren),
    .im_raddr         (im_raddr),
    .im_rdata_q       (im_rdata_q),
    .active_q         (active_q),
    .all_inactive     (all_inactive),
    .skip_backpressure(skip_backpressure),
    .skip_all_full    (skip_all_full),
    .pd_taken         (pd_taken),
    .pd_next_pc       (pd_next_pc),
    .rr_q             (rr_q),
    .rr_mask_q        (rr_mask_q),
    .fd_oh_q          (fd_oh_q)
);
