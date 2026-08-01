// smem_unit_sva — bound-in checker for smem_unit (rtl/formal: never
// synthesized; attached by smem_unit_bind.sv, which is added only to the
// Verilated TB sources and to future SymbiYosys file lists).
//
// DIVISION OF LABOUR. WHICH CYCLE each event lands on is an equality against an
// independent restatement of spec §5.7's occupancy, and that lives in the L1
// suite's countdown model (tb/smem_unit/) and, later, in the L3 lockstep
// against SharedMemoryUnit. What lives here is the family of claims that are
// INVARIANTS rather than equalities — the ones a bounded model check covers
// over input spaces no directed stimulus reaches:
//
//   * PORT-MUX EXCLUSIVITY. Each bank port mux is a 2:1 select on the external
//     requester's enable, and the unit's header claims its two sources are
//     exclusive BY PROTOCOL rather than by priority logic. That claim is only
//     true if the unit never pops into a granted port, so it is an obligation
//     here — stated twice, once on the internal enables and once at the port
//     boundary, because the second form is what a driver can actually observe.
//   * NO LOSS, NO DUPLICATION. Every pop starts exactly one access, no access
//     starts without a pop, and a second pop can never overwrite a live one.
//   * TERMINATION. The residual strictly shrinks while it is non-empty, and the
//     whole occupancy is bounded by 34 cycles — 1 + the 32-way worst case + 1.
//     Without these a broken election hangs the unit rather than answering
//     wrongly, and a hang reports nothing.
//   * LOSER-HOLDS. While the arbiter withholds the take, the result buffer
//     re-presents the same warp / dest / data indefinitely and clears only on a
//     take.
//   * THE NO-FAULT PATH. An out-of-range lane never causes a bank access on the
//     SIMT path, in either direction.
//
// The checker reads five internal signals (`busy_q`, `residual_q`, `fifo_pop`,
// `drain_rd_en`, `drain_wr_en`) plus the pending entry's word vector, because
// four of the obligations above are ABOUT that internal structure and have no
// port-level statement: the port muxes are internal, and the residual is the
// thing whose termination is being claimed. Everything else is derived from the
// boundary alone. Where a claim has both forms, both are asserted.
//
// THE RANGE TEST IS RE-DERIVED, NOT TRANSCRIBED. The unit decides in-range by
// testing that the word's bits above the in-range field are all zero; here it
// is an unsigned magnitude compare against SIZE_WORDS. A shared error in the
// field split is what that buys.
//
// a_* are ASSUMPTIONS on the drivers (the interface legality the unit's header
// declares undefined and deliberately leaves unguarded); p_* are the unit's
// obligations; c_* are reachability covers.
module smem_unit_sva (
    input logic                                              clk,
    input logic                                              rst_n,

    // ---- boundary ---------------------------------------------------------
    input logic                                              fifo_push,
    // UNUSEDSIGNAL waiver: only the entry's active_mask carries an obligation
    // here (§2.6's non-zero contract); the payload is checked at the boundary
    // by the L1 suite, not by an invariant.
    /* verilator lint_off UNUSEDSIGNAL */
    input smem_pkg::smem_fifo_entry_t                        fifo_entry,
    /* verilator lint_on UNUSEDSIGNAL */
    input logic                                              fifo_full_q,
    input logic [$clog2(smem_pkg::FIFO_DEPTH+1)-1:0]         fifo_size_q,

    input logic                                              wb_valid_q,
    input logic [smem_pkg::WARP_W-1:0]                       wb_warp_q,
    input logic [smem_pkg::DEST_W-1:0]                       wb_dest_q,
    input logic [smem_pkg::LANES*smem_pkg::WORD_W-1:0]       wb_data_q,
    input logic                                              wb_take,

    input logic                                              strm_rd_en,
    input logic                                              strm_owned_q,
    input logic                                              strm_acquire,
    input logic                                              strm_port_busy_q,

    input logic                                              eng_wr_en,
    input logic                                              eng_owned_q,
    input logic                                              eng_acquire,
    input logic                                              eng_wr_port_busy_q,

    input logic                                              store_path_quiescent_q,

    // ---- internals the port-mux and termination claims are about ----------
    input logic                                              fifo_head_valid_q,
    input logic                                              fifo_pop,
    input logic                                              busy_q,
    input logic                                              pend_is_load_q,
    input logic [smem_pkg::LANES*smem_pkg::WORD_IDX_W-1:0]   pend_word_q,
    input logic [smem_pkg::LANES-1:0]                        residual_q,
    input logic [smem_pkg::LANES-1:0]                        serve,
    input logic [smem_pkg::BANKS-1:0]                        drain_rd_en,
    input logic [smem_pkg::BANKS-1:0]                        drain_wr_en
);

    localparam int LANES  = smem_pkg::LANES;
    localparam int WIDX_W = smem_pkg::WORD_IDX_W;
    localparam int SEL_W  = smem_pkg::BANK_SEL_W;
    localparam int DEPTH  = smem_pkg::FIFO_DEPTH;

    localparam logic [WIDX_W-1:0] SIZE_WORDS_V = smem_pkg::SIZE_WORDS[WIDX_W-1:0];

    // The whole drain is bounded by 1 (the pop-to-first-election edge) + the
    // 32-way worst case + 1 (the capture behind the last election).
    localparam int OCCUPANCY_MAX = 2 + LANES;

    logic [WIDX_W-1:0] lane_w [LANES];
    logic [SEL_W-1:0]  lane_b [LANES];
    genvar gl;
    generate
    for (gl = 0; gl < LANES; gl++) begin : g_lane
        assign lane_w[gl] = pend_word_q[gl*WIDX_W +: WIDX_W];
        assign lane_b[gl] = lane_w[gl][SEL_W-1:0];
    end
    endgenerate

    // An out-of-range lane must never cause a bank access on the SIMT path.
    // Derived per LANE (the unit derives it per bank off the elected word), so
    // the two agree only if the rule itself is what both implement.
    logic oob_read_free;
    logic oob_write_free;
    always_comb begin
        oob_read_free  = 1'b1;
        oob_write_free = 1'b1;
        for (int i = 0; i < LANES; i++) begin
            if (serve[i] && (lane_w[i] >= SIZE_WORDS_V)) begin
                if (drain_rd_en[lane_b[i]]) oob_read_free  = 1'b0;
                if (drain_wr_en[lane_b[i]]) oob_write_free = 1'b0;
            end
        end
    end

    // -----------------------------------------------------------------------
    // Assumptions on the drivers (the header's unguarded input contracts)
    // -----------------------------------------------------------------------
    a_no_push_when_full: assume property (@(posedge clk) disable iff (!rst_n)
        fifo_push |-> !fifo_full_q);
    a_active_mask_nonzero: assume property (@(posedge clk) disable iff (!rst_n)
        fifo_push |-> (fifo_entry.active_mask != '0));
    a_take_only_when_valid: assume property (@(posedge clk) disable iff (!rst_n)
        wb_take |-> wb_valid_q);
    a_strm_acquire_when_free: assume property (@(posedge clk) disable iff (!rst_n)
        strm_acquire |-> !strm_port_busy_q);
    a_eng_acquire_when_free: assume property (@(posedge clk) disable iff (!rst_n)
        eng_acquire |-> !eng_wr_port_busy_q);
    a_eng_wr_under_grant: assume property (@(posedge clk) disable iff (!rst_n)
        eng_wr_en |-> eng_owned_q);
    a_strm_rd_under_grant: assume property (@(posedge clk) disable iff (!rst_n)
        strm_rd_en |-> strm_owned_q);
    a_no_x_ctrl: assume property (@(posedge clk) disable iff (!rst_n)
        !$isunknown({fifo_push, wb_take, strm_rd_en, strm_owned_q, strm_acquire,
                     eng_wr_en, eng_owned_q, eng_acquire}));

    // -----------------------------------------------------------------------
    // Port-mux exclusivity (the header's "no arbitration needed" claim)
    // -----------------------------------------------------------------------
    p_read_mux_exclusive: assert property (@(posedge clk) disable iff (!rst_n)
        !(strm_rd_en && (|drain_rd_en)));
    p_write_mux_exclusive: assert property (@(posedge clk) disable iff (!rst_n)
        !(eng_wr_en && (|drain_wr_en)));
    // The same claim where a driver can see it: a granted stream read cycle
    // never coincides with an in-flight load, nor an engine write with an
    // in-flight store.
    p_no_load_under_stream: assert property (@(posedge clk) disable iff (!rst_n)
        !(strm_rd_en && strm_port_busy_q));
    p_no_store_under_engine: assert property (@(posedge clk) disable iff (!rst_n)
        !(eng_wr_en && eng_wr_port_busy_q));
    // An access drains in ONE direction: a SHLD touches read ports only, a SHST
    // write ports only, which is what makes the two grants independent.
    p_drain_one_direction: assert property (@(posedge clk) disable iff (!rst_n)
        (drain_rd_en & drain_wr_en) == '0);
    p_read_drain_is_load: assert property (@(posedge clk) disable iff (!rst_n)
        (|drain_rd_en) |-> (busy_q && pend_is_load_q));
    p_write_drain_is_store: assert property (@(posedge clk) disable iff (!rst_n)
        (|drain_wr_en) |-> (busy_q && !pend_is_load_q));

    // -----------------------------------------------------------------------
    // No loss, no duplication
    // -----------------------------------------------------------------------
    // A pop starts exactly one access...
    p_pop_starts_access: assert property (@(posedge clk) disable iff (!rst_n)
        fifo_pop |=> busy_q);
    // ...no access starts without one...
    p_busy_needs_pop: assert property (@(posedge clk) disable iff (!rst_n)
        $rose(busy_q) |-> $past(fifo_pop));
    // ...and a second pop can never overwrite a live one, which is the shape a
    // silent entry loss would take here.
    p_single_in_flight: assert property (@(posedge clk) disable iff (!rst_n)
        busy_q |-> !fifo_pop);
    p_pop_needs_head: assert property (@(posedge clk) disable iff (!rst_n)
        fifo_pop |-> fifo_head_valid_q);
    p_size_bounded: assert property (@(posedge clk) disable iff (!rst_n)
        fifo_size_q <= DEPTH[$clog2(DEPTH+1)-1:0]);
    p_full_is_size: assert property (@(posedge clk) disable iff (!rst_n)
        fifo_full_q == (fifo_size_q == DEPTH[$clog2(DEPTH+1)-1:0]));

    // -----------------------------------------------------------------------
    // Termination
    // -----------------------------------------------------------------------
    // The residual STRICTLY shrinks while it is non-empty: nothing re-enters
    // it, and at least one lane retires per step. Together with its finite
    // width that is the drain's termination proof.
    p_residual_monotone: assert property (@(posedge clk) disable iff (!rst_n)
        (residual_q != '0) |=> ((residual_q & ~$past(residual_q)) == '0));
    p_residual_strict: assert property (@(posedge clk) disable iff (!rst_n)
        (residual_q != '0) |=> (residual_q != $past(residual_q)));
    // A pop can never land on a live residual (it would restart the drain
    // mid-access and lose the entry that was in flight).
    p_no_pop_while_residual: assert property (@(posedge clk) disable iff (!rst_n)
        (residual_q != '0) |-> !fifo_pop);
    // The whole occupancy is bounded: within 1 + 32 + 1 cycles of the pop the
    // access has either freed the port or presented its result.
    p_occupancy_bounded: assert property (@(posedge clk) disable iff (!rst_n)
        fifo_pop |-> ##[1:OCCUPANCY_MAX] (!busy_q || wb_valid_q));

    // -----------------------------------------------------------------------
    // The writeback edge (spec §5.7's loser-holds)
    // -----------------------------------------------------------------------
    p_wb_holds: assert property (@(posedge clk) disable iff (!rst_n)
        (wb_valid_q && !wb_take) |=>
            (wb_valid_q && $stable(wb_data_q) && $stable(wb_warp_q) &&
             $stable(wb_dest_q)));
    p_wb_clears_on_take: assert property (@(posedge clk) disable iff (!rst_n)
        (wb_valid_q && wb_take) |=> !wb_valid_q);
    // spec §5.7's x0 drop: a writeback is never presented for x0.
    p_wb_dest_nonzero: assert property (@(posedge clk) disable iff (!rst_n)
        wb_valid_q |-> (wb_dest_q != '0));
    // A held result is an in-flight LOAD, which is what makes the read port
    // stay busy across the hold.
    p_wb_implies_load_busy: assert property (@(posedge clk) disable iff (!rst_n)
        wb_valid_q |-> (busy_q && pend_is_load_q && strm_port_busy_q));

    // -----------------------------------------------------------------------
    // The committed predicates
    // -----------------------------------------------------------------------
    // One access at a time, so the two port-busy predicates are never both set.
    p_ports_exclusive: assert property (@(posedge clk) disable iff (!rst_n)
        !(strm_port_busy_q && eng_wr_port_busy_q));
    p_busy_is_one_port: assert property (@(posedge clk) disable iff (!rst_n)
        busy_q == (strm_port_busy_q || eng_wr_port_busy_q));
    // spec §5.7's BARRIER-release obligation: quiescent implies no SIMT store
    // is queued OR draining. Stated as the implication rather than the
    // definition, so a MORE conservative predicate would still pass.
    p_quiescent_no_store: assert property (@(posedge clk) disable iff (!rst_n)
        store_path_quiescent_q |-> (!fifo_head_valid_q && !eng_wr_port_busy_q));

    // -----------------------------------------------------------------------
    // The clamp-tolerant no-fault path
    // -----------------------------------------------------------------------
    p_oob_no_bank_read: assert property (@(posedge clk) disable iff (!rst_n)
        oob_read_free);
    p_oob_no_bank_write: assert property (@(posedge clk) disable iff (!rst_n)
        oob_write_free);

    // -----------------------------------------------------------------------
    // X-discipline
    // -----------------------------------------------------------------------
    p_ctrl_no_x: assert property (@(posedge clk) disable iff (!rst_n)
        !$isunknown({wb_valid_q, strm_port_busy_q, eng_wr_port_busy_q,
                     store_path_quiescent_q, fifo_full_q, fifo_size_q}));
    p_wb_no_x: assert property (@(posedge clk) disable iff (!rst_n)
        wb_valid_q |-> !$isunknown({wb_warp_q, wb_dest_q, wb_data_q}));

    // -----------------------------------------------------------------------
    // Reachability covers -- what the stimulus that ran actually visited
    // -----------------------------------------------------------------------
    c_load_access: cover property (@(posedge clk) disable iff (!rst_n)
        fifo_pop ##1 (busy_q && pend_is_load_q));
    c_store_access: cover property (@(posedge clk) disable iff (!rst_n)
        fifo_pop ##1 (busy_q && !pend_is_load_q));
    // The worst case: a residual that takes the full 32 steps to empty.
    c_worst_case: cover property (@(posedge clk) disable iff (!rst_n)
        (residual_q == {LANES{1'b1}}) ##1 (residual_q != '0) [*30]);
    // The one-cycle acquisition race in each direction.
    c_strm_acquire_race: cover property (@(posedge clk) disable iff (!rst_n)
        strm_acquire && !strm_owned_q && fifo_head_valid_q && !busy_q);
    c_eng_acquire_race: cover property (@(posedge clk) disable iff (!rst_n)
        eng_acquire && !eng_owned_q && fifo_head_valid_q && !busy_q);
    // A result withheld for more than one cycle, and one taken immediately.
    c_wb_long_hold: cover property (@(posedge clk) disable iff (!rst_n)
        (wb_valid_q && !wb_take) [*4]);
    c_wb_immediate_take: cover property (@(posedge clk) disable iff (!rst_n)
        $rose(wb_valid_q) && wb_take);
    // The two concurrencies the dual-port banks exist to allow.
    c_store_during_stream: cover property (@(posedge clk) disable iff (!rst_n)
        strm_rd_en && (|drain_wr_en));
    c_load_during_engine_write: cover property (@(posedge clk) disable iff (!rst_n)
        eng_wr_en && (|drain_rd_en));
    // An out-of-range lane actually retired, so the no-fault properties are not
    // vacuous.
    c_oob_lane_served: cover property (@(posedge clk) disable iff (!rst_n)
        (|serve) && (lane_w[0] >= SIZE_WORDS_V) && serve[0]);
    c_fifo_full: cover property (@(posedge clk) disable iff (!rst_n)
        fifo_full_q);
    c_x0_load: cover property (@(posedge clk) disable iff (!rst_n)
        $fell(busy_q) && $past(pend_is_load_q) && !$past(wb_valid_q));

endmodule
