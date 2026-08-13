// wb_arbiter — the writeback arbiter (spec §4.7): the single physically
// one-port GPRF writeback, arbitrated by the fixed single-winner priority
// lattice
//
//     gather-file load  >  shared-memory completion  >  reserved fixed
//     writeback (a due divide counts as fixed)  >  opportunistic divide
//     drain  >  idle
//
// with NO fairness mechanism among the fixed units — fixed-vs-fixed and
// fixed-vs-due-divide contention CANNOT occur, by the scheduler's binding
// writeback bitmap (§4.3). That mutual exclusion is this unit's central
// input contract (a TB-legality obligation until the scheduler exists; a
// first-class SVA target at settle): at most one due writeback — one fixed
// client valid, or the divide due — presents on any cycle.
//
// STRUCTURE. The pick is COMBINATIONAL over the clients' REGISTERED faces;
// the winner's fields drive the GPRF write port the same cycle (the banks
// capture at the edge — one-cycle whole-warp commit, §7), and the committed
// decision registers into the cmt_* pulse, visible the following cycle —
// which is §8's clear timing ("clears are visible to the scheduler at the
// next cycle boundary, triggered by the arbiter's selection"). The future
// scoreboard consumes cmt_*; until then it is the TB's observability face.
// This module's registers never freeze (the sim arbiter's commit is
// ungated): the port keeps working on a stall cycle — that is the point of
// the stall.
//
// THE WRITEBACK STALL (§4.7, timing_discipline row 16). wb_stall asserts,
// combinationally off the registered client valids, exactly when an
// LDST-typed source takes the port while a due reserved-slot writeback must
// hold — and NEVER on LDST-vs-LDST contention (the loser-holds mechanic
// absorbs that without freezing anything). Consumers: the operand collector
// and (at bring-up) the TB standing in for the scheduler and units. The
// displaced due client simply keeps presenting (hold-until-take) and wins a
// later cycle.
//
// CLIENT FACES. Six, in the §4.7 source set:
//   wbr_*  the gather file's load writeback — pin-for-pin
//          lsu_gather_file's face (wbr_valid_q holds until wbr_accept;
//          wbr_accept is ILLEGAL while !wbr_valid_q).
//   swb_*  the SMEM unit's completion — pin-for-pin smem_unit's wb_* face
//          (no mask: a completed SHLD presents a full 32-lane packet; the
//          unit is structurally exempt from the freeze, §4.7/row 20).
//   fx_*   the three fixed-latency single-entry buffers (§4.7), index by
//          dispatch_pkg::FIXED_ALU/MUL/SFU. Hold-until-take. A unit whose
//          op targets x0 presents NOTHING (§4.7) — dest 0 never legally
//          appears on a valid face (belt-and-braces: this module's gw_en
//          discards it, the per-client x0 terms below).
//   dv_*   the divide completion-FIFO front (§4.6): valid = front exists,
//          due = its reserved bitmap slot is THIS cycle (due implies valid).
//          Takes tier 3 when due, tier 4 (opportunistic, port otherwise
//          idle) when merely buffered.
// All client faces are PROVISIONAL TB-driven at bring-up except the two
// pin-for-pin real producers, which compose at integration.
module wb_arbiter (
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

    // Fixed-unit single-entry buffers in (REGISTERED forward; §4.7).
    // (packed client-major vectors — client i at [i*W +: W]; the multi-
    // frontend subset has no unpacked-array ports)
    input  logic [dispatch_pkg::NUM_FIXED-1:0]     fx_valid_q,
    input  logic [dispatch_pkg::NUM_FIXED*dispatch_pkg::WARP_W-1:0]    fx_warp_q,
    input  logic [dispatch_pkg::NUM_FIXED*dispatch_pkg::DEST_W-1:0]    fx_dest_q,
    input  logic [dispatch_pkg::NUM_FIXED*dispatch_pkg::LANES-1:0]     fx_mask_q,
    input  logic [dispatch_pkg::NUM_FIXED*dispatch_pkg::OPERAND_W-1:0] fx_data_q,

    // Divide completion-FIFO front in (REGISTERED forward; §4.6/§4.7).
    input  logic                                   dv_valid_q,
    input  logic                                   dv_due_q,
    input  logic [dispatch_pkg::WARP_W-1:0]        dv_warp_q,
    input  logic [dispatch_pkg::DEST_W-1:0]        dv_dest_q,
    input  logic [dispatch_pkg::LANES-1:0]         dv_mask_q,
    input  logic [dispatch_pkg::OPERAND_W-1:0]     dv_data_q,

    // GPRF write drive out (COMBINATIONAL forward: the synchronous-RAM
    // address-port shape — gprf_file's banks capture these at the edge;
    // nothing else reads them).
    output logic                                   gw_en,
    output logic [dispatch_pkg::WARP_W-1:0]        gw_warp,
    output logic [dispatch_pkg::DEST_W-1:0]        gw_reg,
    output logic [dispatch_pkg::LANES-1:0]         gw_mask,
    output logic [dispatch_pkg::OPERAND_W-1:0]     gw_data,

    // Committed-writeback pulse out (REGISTERED forward): the §8
    // scoreboard-clear timing — cmt_valid_q && cmt_dest_q != 0 clears
    // (cmt_warp_q, cmt_dest_q) pending state, visible the cycle after the
    // port committed. cmt_mask_q rides for observability (§2.6).
    output logic                                   cmt_valid_q,
    output logic [dispatch_pkg::WARP_W-1:0]        cmt_warp_q,
    output logic [dispatch_pkg::DEST_W-1:0]        cmt_dest_q,
    output logic [dispatch_pkg::LANES-1:0]         cmt_mask_q,

    // Stall history out (REGISTERED backward): "was the previous cycle
    // stalled" — the future ALU's once-per-branch dedup consumer
    // (timing_discipline row 17).
    output logic                                   was_stalled_q,

    // Backward control out (COMBINATIONAL: producer this module; consumers
    // opcol + the frozen front end / units, §4.7; asserted = blocking).
    output logic                                   wb_stall,

    // Backward control out (COMBINATIONAL client grants; each is ILLEGAL
    // while its face's valid is low — consume-on-take, pure read: the
    // client's own registers advance on it).
    output logic                                   wbr_accept,
    output logic                                   swb_take,
    output logic [dispatch_pkg::NUM_FIXED-1:0]     fx_take,
    output logic                                   dv_take
);

    // ---- classification (all over registered client state) -----------------
    logic ldst_present;
    logic fixed_present;
    logic div_due;
    logic div_front;
    assign ldst_present  = wbr_valid_q || swb_valid_q;
    assign fixed_present = |fx_valid_q;
    assign div_due       = dv_valid_q && dv_due_q;
    assign div_front     = dv_valid_q;

    // ---- the §4.7 stall: LDST takes the port while a due writeback holds.
    // Never asserted on LDST-vs-LDST (tier 1 vs tier 2 is loser-holds).
    assign wb_stall = ldst_present && (fixed_present || div_due);

    // ---- single-winner pick (the lattice) ----------------------------------
    logic w_gather;
    logic w_smem;
    logic [dispatch_pkg::NUM_FIXED-1:0] w_fixed;
    logic w_div;
    assign w_gather = wbr_valid_q;
    assign w_smem   = !wbr_valid_q && swb_valid_q;
    // Input contract: fx_valid_q is one-hot-or-zero and never coincides with
    // div_due (the §4.3 bitmap guarantee) — so no priority encode is needed
    // among the fixed clients; the AND-OR below is order-free (the godwit
    // idiom).
    assign w_fixed  = ldst_present ? '0 : fx_valid_q;
    assign w_div    = !ldst_present && !fixed_present && div_front;

    assign wbr_accept = w_gather;
    assign swb_take   = w_smem;
    assign fx_take    = w_fixed;
    assign dv_take    = w_div;

    // ---- per-client x0 terms (§7's discard, computed where it is cheap) ----
    // Each client's dest-nonzero is a 5-bit OR off its own REGISTERED face,
    // in parallel with the lattice — so the write drive's x0 gate adds no
    // level after the winner mux. A serial (muxed-dest != 0) compare instead
    // would sit between the mux and all 64 bank write-enable pins. Producers
    // never legally present an x0 result (§4.7); these terms are the
    // structural belt-and-braces that keeps rows {warp, 0} never-written.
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
                |fx_dest_q[gi*dispatch_pkg::DEST_W +: dispatch_pkg::DEST_W];
        end
    endgenerate
    assign dv_nz = |dv_dest_q;

    // ---- winner field mux: one-hot AND-OR over the six faces ---------------
    // (the P33 watch cone: ~6 × OPERAND_W into the write port).
    logic                               win_valid;
    logic [dispatch_pkg::WARP_W-1:0]    win_warp;
    logic [dispatch_pkg::DEST_W-1:0]    win_dest;
    logic [dispatch_pkg::LANES-1:0]     win_mask;
    logic [dispatch_pkg::OPERAND_W-1:0] win_data;

    // The write drive's enable: the winner exists AND its destination is
    // architectural — the one-hot AND of each winner term with its client's
    // pre-computed nonzero bit, still a single AND-OR level.
    logic win_arch;
    always_comb begin
        win_valid = w_gather || w_smem || (|w_fixed) || w_div;
        win_arch  = (w_gather && wbr_nz) || (w_smem && swb_nz)
                    || (|(w_fixed & fx_nz)) || (w_div && dv_nz);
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
        for (int i = 0; i < dispatch_pkg::NUM_FIXED; i++) begin
            if (w_fixed[i]) begin
                win_warp = win_warp | fx_warp_q[i*dispatch_pkg::WARP_W +: dispatch_pkg::WARP_W];
                win_dest = win_dest | fx_dest_q[i*dispatch_pkg::DEST_W +: dispatch_pkg::DEST_W];
                win_mask = win_mask | fx_mask_q[i*dispatch_pkg::LANES +: dispatch_pkg::LANES];
                win_data = win_data | fx_data_q[i*dispatch_pkg::OPERAND_W +: dispatch_pkg::OPERAND_W];
            end
        end
        if (w_div) begin
            win_warp = win_warp | dv_warp_q;
            win_dest = win_dest | dv_dest_q;
            win_mask = win_mask | dv_mask_q;
            win_data = win_data | dv_data_q;
        end
    end

    // ---- GPRF write drive (captured by the banks at this cycle's edge) -----
    assign gw_en   = win_arch;
    assign gw_warp = win_warp;
    assign gw_reg  = win_dest;
    assign gw_mask = win_mask;
    assign gw_data = win_data;

    // ---- committed-decision rank (never frozen — see header) ---------------
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            cmt_valid_q   <= 1'b0;
            was_stalled_q <= 1'b0;
        end else begin
            cmt_valid_q   <= win_valid;
            was_stalled_q <= wb_stall;
        end
    end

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
