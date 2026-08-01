// Attaches smem_conflict_drain_sva to every smem_conflict_drain instance.
// TB/formal-only: added to the Verilated TB sources (and future SymbiYosys
// file lists), never to a synthesis file list.
bind smem_conflict_drain smem_conflict_drain_sva u_smem_conflict_drain_sva (
    .residual (residual),
    .lane_word(lane_word),
    .serve    (serve),
    .bank_sel (bank_sel),
    .bank_word(bank_word),
    .bank_row (bank_row),
    .bank_lane(bank_lane)
);
