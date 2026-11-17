// wb_arbiter -- the §4.7 writeback arbiter: the one-port GPRF write, arbitrated by the fixed
// single-winner lattice gather load > SMEM completion > reserved fixed or due divide >
// opportunistic divide > idle, with the registered writeback stall that freezes the domain.
//
// Spec: §4.7 (lattice, stall, skid ranks), §4.3 (writeback bitmap), §7 (x0 discard), §8 (clear).
// Sim mirror: timing/writeback_arbiter.cpp (WritebackArbiter).
//
// Ports:
//   wbr_*         REGISTERED forward in: lsu_gather_file's load writeback (holds to wbr_accept).
//   swb_*         REGISTERED forward in: the SMEM unit's completion (full mask, never frozen).
//   fx_*          COMBINATIONAL forward in: the fixed units' selected faces, client-major by
//                 dispatch_pkg::FIXED_*; each unit selects its held entry while frozen.
//   dv_*          REGISTERED forward in: the divide completion slot; due implies valid.
//   gw_*          COMBINATIONAL forward out: gprf_file's write port, captured at this edge.
//   cmt_*         REGISTERED forward out: the committed winner, the §8 pending-clear pulse.
//   wb_stall_q    REGISTERED backward out: STALL_REPL replicas of the stall, one per consumer.
//   was_frozen_q  REGISTERED backward out: the previous edge was frozen (dedup key).
//   grants        COMBINATIONAL backward out: wbr_accept, swb_take, dv_take consume the
//                 client's entry; fx_take is observability only.
//
// Invariants:
//   1. Input contract: fx_valid is one-hot-or-zero per logical cycle (the §4.3 bitmap).
//   2. Input contract: a valid fixed face meets a due divide only while wb_stall_q[0].
//   3. Each grant is high only while its client's valid is high.
//   4. The stall is asserted only when an LDST source takes the port beside a due writeback.
//   5. This module's registers never freeze; the port keeps working on a frozen cycle.
//   6. gw_en is never high for dest 0 (§7), so rows {warp, 0} are never written.
//   7. cmt_valid_q pulses for an x0 winner too; the scoreboard owns the x0 clear test.
//
// wb_stall_d and fc_* are kept nodes; unkept, synthesis folds each into its consumers.
module wb_arbiter #(
    // Replicas of the stall flop (§4.7), one per freeze-domain consumer; identical behaviour
    // for any value >= 1.
    parameter int unsigned STALL_REPL = 1
) (
    input  logic                                   clk,
    input  logic                                   rst_n,

    // Gather-file load writeback in (REGISTERED forward; §5.2.1).
    input  logic                                   wbr_valid_q,
    input  logic [dispatch_pkg::WARP_W-1:0]        wbr_warp_q,
    input  logic [dispatch_pkg::DEST_W-1:0]        wbr_dest_q,
    input  logic [dispatch_pkg::LANES-1:0]         wbr_mask_q,
    input  logic [dispatch_pkg::OPERAND_W-1:0]     wbr_data_q,

    // Shared-memory completion in (REGISTERED forward; §5.7).
    input  logic                                   swb_valid_q,
    input  logic [dispatch_pkg::WARP_W-1:0]        swb_warp_q,
    input  logic [dispatch_pkg::DEST_W-1:0]        swb_dest_q,
    input  logic [dispatch_pkg::OPERAND_W-1:0]     swb_data_q,

    // Fixed-unit selected faces in (COMBINATIONAL forward; §4.7): already the entry this cycle
    // owes the port. Packed client-major, client i at [i*W +: W].
    input  logic [dispatch_pkg::NUM_FIXED-1:0]     fx_valid,
    input  logic [dispatch_pkg::NUM_FIXED*dispatch_pkg::WARP_W-1:0]    fx_warp,
    input  logic [dispatch_pkg::NUM_FIXED*dispatch_pkg::DEST_W-1:0]    fx_dest,
    input  logic [dispatch_pkg::NUM_FIXED*dispatch_pkg::LANES-1:0]     fx_mask,
    input  logic [dispatch_pkg::NUM_FIXED*dispatch_pkg::OPERAND_W-1:0] fx_data,

    // Divide completion slot in (REGISTERED forward; §4.6/§4.7).
    input  logic                                   dv_valid_q,
    input  logic                                   dv_due_q,
    input  logic [dispatch_pkg::WARP_W-1:0]        dv_warp_q,
    input  logic [dispatch_pkg::DEST_W-1:0]        dv_dest_q,
    input  logic [dispatch_pkg::LANES-1:0]         dv_mask_q,
    input  logic [dispatch_pkg::OPERAND_W-1:0]     dv_data_q,

    // GPRF write drive out (COMBINATIONAL forward): gprf_file's banks capture it at the edge.
    output logic                                   gw_en,
    output logic [dispatch_pkg::WARP_W-1:0]        gw_warp,
    output logic [dispatch_pkg::DEST_W-1:0]        gw_reg,
    output logic [dispatch_pkg::LANES-1:0]         gw_mask,
    output logic [dispatch_pkg::OPERAND_W-1:0]     gw_data,

    // Committed-writeback pulse out (REGISTERED forward, §8): the cycle after the port commits;
    // scoreboard clears (cmt_warp_q, cmt_dest_q) when cmt_dest_q != 0. cmt_mask_q is observability.
    output logic                                   cmt_valid_q,
    output logic [dispatch_pkg::WARP_W-1:0]        cmt_warp_q,
    output logic [dispatch_pkg::DEST_W-1:0]        cmt_dest_q,
    output logic [dispatch_pkg::LANES-1:0]         cmt_mask_q,

    // The freeze (REGISTERED backward): a consumer reading its replica high holds its state at
    // the edge ending that cycle. Never re-registered: a second rank would outrun the skid.
    output logic [STALL_REPL-1:0]                  wb_stall_q,

    // The previous edge was frozen: the dedup key for once-per-presentation consumers (ALU
    // branch redirect, reconv_stack; timing_discipline.md row 17).
    output logic                                   was_frozen_q,

    // Client grants (COMBINATIONAL backward): each high only while its client's valid is high;
    // the client consumes its entry on it.
    output logic                                   wbr_accept,
    output logic                                   swb_take,
    // Observability only: a fixed unit's ranks advance on the freeze, not on a grant.
    output logic [dispatch_pkg::NUM_FIXED-1:0]     fx_take,
    output logic                                   dv_take
);

    // Elaboration guard, in the house static-assert idiom.
    localparam int BAD_STALL_REPL = (STALL_REPL < 1) ? 1 : 0;
    generate
    if (BAD_STALL_REPL != 0) begin : g_stall_repl_guard
        wb_arbiter_stall_replica_count_must_be_at_least_one u_static_assert ();
    end
    endgenerate

    // ---- classification (over registered client state)
    logic ldst_present;
    logic fixed_present;
    logic div_due;
    logic div_front;
    assign ldst_present  = wbr_valid_q || swb_valid_q;
    assign fixed_present = |fx_valid;
    assign div_due       = dv_valid_q && dv_due_q;
    assign div_front     = dv_valid_q;

    // ---- §4.7 stall equation: an LDST source takes the port while a due writeback holds
    // (never on LDST-vs-LDST, where the loser holds). Kept as a named node so a physical
    // constraint can target the equation rather than its replicas.
    (* keep = 1, dont_touch = "yes" *) logic wb_stall_d;
    assign wb_stall_d = ldst_present && (fixed_present || div_due);

    // ---- single-winner pick (the lattice)
    logic w_gather;
    logic w_smem;
    logic [dispatch_pkg::NUM_FIXED-1:0] w_fixed;
    logic w_div;
    assign w_gather = wbr_valid_q;
    assign w_smem   = !wbr_valid_q && swb_valid_q;
    // fx_valid is one-hot-or-zero (invariant 1), so the fixed clients need no priority encode.
    assign w_fixed = !ldst_present ? fx_valid : '0;
    assign w_div   = !ldst_present && !fixed_present && div_front;

    assign wbr_accept = w_gather;
    assign swb_take   = w_smem;
    assign fx_take    = w_fixed;
    assign dv_take    = w_div;

    // ---- per-client x0 terms (§7 discard)
    // Each client's dest-nonzero, off its own face in parallel with the lattice, so the x0
    // gate adds no level after the winner mux. Producers never present an x0 result (§4.7);
    // these terms keep rows {warp, 0} unwritten regardless.
    logic wbr_nz;
    logic swb_nz;
    logic [dispatch_pkg::NUM_FIXED-1:0] fx_nz;
    logic dv_nz;
    assign wbr_nz = |wbr_dest_q;
    assign swb_nz = |swb_dest_q;
    genvar gi;
    generate
        for (gi = 0; gi < dispatch_pkg::NUM_FIXED; gi++) begin : g_fx_nz
            assign fx_nz[gi] =
                |fx_dest[gi*dispatch_pkg::DEST_W +: dispatch_pkg::DEST_W];
        end
    endgenerate
    assign dv_nz = |dv_dest_q;

    // ---- winner field mux, level 1: the fixed-class bundle
    // The fixed and divide faces merge off their own valids, independent of the LDST faces, so
    // only three arms reach the write port. Equal to a flat mux: the fixed arms never collide
    // (invariant 1) and w_div implies fc_sel_dv (both require !fixed_present).
    // Kept: unkept, synthesis folds the select back into the level-2 arms.
    logic                                             fc_sel_dv;
    (* keep = 1, dont_touch = "yes" *) logic [dispatch_pkg::WARP_W-1:0]    fc_warp;
    (* keep = 1, dont_touch = "yes" *) logic [dispatch_pkg::DEST_W-1:0]    fc_dest;
    (* keep = 1, dont_touch = "yes" *) logic [dispatch_pkg::LANES-1:0]     fc_mask;
    (* keep = 1, dont_touch = "yes" *) logic [dispatch_pkg::OPERAND_W-1:0] fc_data;
    logic                                             fc_arch;

    assign fc_sel_dv = dv_valid_q && !fixed_present;
    assign fc_arch   = (|(fx_valid & fx_nz)) || (fc_sel_dv && dv_nz);

    always_comb begin
        fc_warp = '0;
        fc_dest = '0;
        fc_mask = '0;
        fc_data = '0;
        for (int i = 0; i < dispatch_pkg::NUM_FIXED; i++) begin
            if (fx_valid[i]) begin
                fc_warp = fc_warp | fx_warp[i*dispatch_pkg::WARP_W +: dispatch_pkg::WARP_W];
                fc_dest = fc_dest | fx_dest[i*dispatch_pkg::DEST_W +: dispatch_pkg::DEST_W];
                fc_mask = fc_mask | fx_mask[i*dispatch_pkg::LANES +: dispatch_pkg::LANES];
                fc_data = fc_data | fx_data[i*dispatch_pkg::OPERAND_W +: dispatch_pkg::OPERAND_W];
            end
        end
        if (fc_sel_dv) begin
            fc_warp = fc_warp | dv_warp_q;
            fc_dest = fc_dest | dv_dest_q;
            fc_mask = fc_mask | dv_mask_q;
            fc_data = fc_data | dv_data_q;
        end
    end

    // ---- winner field mux, level 2: one-hot AND-OR over gather, SMEM and fc_*
    logic                               w_fc;
    logic                               win_valid;
    logic [dispatch_pkg::WARP_W-1:0]    win_warp;
    logic [dispatch_pkg::DEST_W-1:0]    win_dest;
    logic [dispatch_pkg::LANES-1:0]     win_mask;
    logic [dispatch_pkg::OPERAND_W-1:0] win_data;

    // The fixed class's winner term; disjoint from w_gather and w_smem (both need !ldst_present).
    assign w_fc = (|w_fixed) || w_div;

    // Write enable: a winner exists and its destination is not x0.
    logic win_arch;
    always_comb begin
        win_valid = w_gather || w_smem || w_fc;
        win_arch  = (w_gather && wbr_nz) || (w_smem && swb_nz) || (w_fc && fc_arch);
        win_warp  = '0;
        win_dest  = '0;
        win_mask  = '0;
        win_data  = '0;
        if (w_gather) begin
            win_warp = wbr_warp_q;
            win_dest = wbr_dest_q;
            win_mask = wbr_mask_q;
            win_data = wbr_data_q;
        end
        if (w_smem) begin
            win_warp = win_warp | swb_warp_q;
            win_dest = win_dest | swb_dest_q;
            win_mask = win_mask | {dispatch_pkg::LANES{1'b1}};
            win_data = win_data | swb_data_q;
        end
        if (w_fc) begin
            win_warp = win_warp | fc_warp;
            win_dest = win_dest | fc_dest;
            win_mask = win_mask | fc_mask;
            win_data = win_data | fc_data;
        end
    end

    // ---- GPRF write drive (captured by the banks at this cycle's edge)
    assign gw_en   = win_arch;
    assign gw_warp = win_warp;
    assign gw_reg  = win_dest;
    assign gw_mask = win_mask;
    assign gw_data = win_data;

    // ---- committed-decision rank and stall bank (never frozen)
    // Replicas share one D input and are kept distinct so the freeze fan-out splits at the source.
    (* dont_merge, dont_touch = "yes" *) logic [STALL_REPL-1:0] wb_stall_bank_q;

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            cmt_valid_q     <= 1'b0;
            wb_stall_bank_q <= '0;
            was_frozen_q    <= 1'b0;
        end else begin
            cmt_valid_q     <= win_valid;
            wb_stall_bank_q <= {STALL_REPL{wb_stall_d}};
            was_frozen_q    <= wb_stall_q[0];
        end
    end

    assign wb_stall_q = wb_stall_bank_q;

    // no-reset: cmt_{warp,dest,mask}_q are only consumed when cmt_valid_q
    // (reset) is set.
    always_ff @(posedge clk) begin
        if (win_valid) begin
            cmt_warp_q <= win_warp;
            cmt_dest_q <= win_dest;
            cmt_mask_q <= win_mask;
        end
    end

endmodule
