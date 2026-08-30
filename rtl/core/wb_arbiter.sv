// wb_arbiter — the writeback arbiter (spec §4.7): the single physically
// one-port GPRF writeback, arbitrated by the fixed single-winner priority
// lattice
//
//     gather-file load  >  shared-memory completion  >  reserved fixed
//     writeback (a due divide counts as fixed)  >  opportunistic divide
//     drain  >  idle
//
// with NO fairness mechanism among the fixed units — fixed-vs-fixed
// contention CANNOT occur, by the scheduler's binding writeback bitmap
// (§4.3), which admits at most one due maturation per LOGICAL cycle. That
// mutual exclusion is this unit's central input contract (a TB-legality
// obligation until the scheduler exists; a first-class SVA target at
// settle): the fixed faces are one-hot-or-zero per LOGICAL cycle.
//
// STRUCTURE. The pick is COMBINATIONAL over the clients' REGISTERED faces;
// the winner's fields drive the GPRF write port the same cycle (the banks
// capture at the edge — one-cycle whole-warp commit, §7), and the committed
// decision registers into the cmt_* pulse, visible the following cycle —
// which is §8's clear timing ("clears are visible to the scheduler at the
// next cycle boundary, triggered by the arbiter's selection"). The future
// scoreboard consumes cmt_*; until then it is the TB's observability face.
// This module's registers never freeze: the port keeps working on a frozen
// cycle — that is the point of the stall.
//
// THE WRITEBACK STALL (§4.7, timing_discipline row 16), REGISTERED BACKWARD.
// The equation is combinational off the registered client faces — an
// LDST-typed source takes the port while a due reserved-slot writeback must
// hold, and NEVER on LDST-vs-LDST contention (the loser-holds mechanic
// absorbs that without freezing anything). It is then REGISTERED into a
// one-flop replica bank, so the freeze domain holds its state at the edge
// ending the FOLLOWING cycle (`wb_stall_q`). One rank, replicated, never
// re-registered: a consumer that took a second rank would lag by two cycles
// and break the depth bound the skid is sized for. STALL_REPL selects the
// replica count — the composition instantiates one replica per freeze-domain
// consumer, each kept distinct so the fan-out splits at the source, and the
// default of 1 keeps standalone probes and TBs to a single bit. Every replica
// carries the same value on every cycle, so the count is invisible to the
// contract. The two shapes the composition uses are the full bank, whose
// replicas sit local to the consumers they drive, and STALL_REPL == 1, one
// flop for the whole domain on a dedicated high-fan-out network.
//
// The equation stands one select level behind the fixed units' flops now
// that each unit presents its own selected face: flop → the unit's 2:1 face
// select → this equation → the bank flop.
//
// THE EQUATION IS A KEPT NAMED NODE. `wb_stall_d`, the combinational stall
// term that feeds the bank, carries a `keep` attribute on its declaration, so
// it survives in the netlist under its own hierarchical name and a physical
// assignment can be written against it. Absorbed into the bank's input cones
// it would leave no name to constrain, and a constraint written against the
// bank's outputs instead reaches the replicas rather than the equation.
//
// The one-cycle lag is covered INSIDE each fixed unit. A unit's result rank
// is overwritten on every unfrozen edge — the overwrite IS the consume — so
// a due entry preempted by an LDST would be discarded by the successor that
// lands during the lag cycle. Each fixed unit therefore carries a second
// rank behind its result rank and selects between the two under its own
// registered stall pin, presenting ONE face (`fx_*`) to this arbiter: the
// held entry while frozen, the result rank otherwise. The port schedule is
// cycle-for-cycle what an immediately consumed stall gives — the held loser
// drains on the frozen cycle, its successor on the cycle after — and this
// arbiter needs no knowledge of the pair behind the face.
//
// INPUT CONTRACT ON `fx_*`: one-hot-or-zero per logical cycle. A valid fixed
// face may coincide with a due divide ONLY while `wb_stall_q[0]` — a unit
// presenting its held entry beside a divide that came due during the lag
// cycle. The lattice drains the fixed first and the divide on the next
// port-free cycle; neither can starve.
//
// THE WINNER FIELD MUX IS TWO-LEVEL, and the split is a placement statement,
// not an arithmetic one. Level 1 merges the four faces that never reach the
// register file directly — the three fixed units and the divide — into one
// kept `fc_*` bundle, selected off those faces' own valids rather than off the
// lattice, so the node carries no LDST dependence and the fitter is free to
// place it among the execution units that drive it. Level 2 is a three-arm
// one-hot AND-OR: gather, SMEM, and that one bundle. Only level 2's arms have
// to reach the GPRF bank columns, so what converges on the write-port
// neighbourhood is three 1,024-bit sources instead of six. The fields, the
// grants, the lattice, the stall equation and the schedule are exactly what a
// flat six-arm mux gives; only the netlist topology differs, which is the
// quantity routing is decided by. The `keep` on `fc_*` is what makes it real —
// unkept, synthesis folds the intermediate select back into the arms and the
// fan-out re-converges.
//
// CLIENT FACES. Six, over the §4.7 source set:
//   wbr_*  the gather file's load writeback — pin-for-pin
//          lsu_gather_file's face (wbr_valid_q holds until wbr_accept;
//          wbr_accept is ILLEGAL while !wbr_valid_q).
//   swb_*  the SMEM unit's completion — pin-for-pin smem_unit's wb_* face
//          (no mask: a completed SHLD presents a full 32-lane packet; the
//          unit is structurally exempt from the freeze, §4.7/row 20).
//   fx_*   the three fixed-latency units' selected faces (§4.7), index by
//          dispatch_pkg::FIXED_ALU/MUL/SFU. A unit whose op targets x0
//          presents NOTHING (§4.7) — dest 0 never legally appears on a
//          valid face (belt-and-braces: this module's gw_en discards it,
//          the per-client x0 terms below).
//   dv_*   the divide completion slot (§4.6): valid = a result waits,
//          due = its reserved bitmap slot is THIS cycle (due implies valid).
//          Takes tier 3 when due, tier 4 (opportunistic, port otherwise
//          idle) when merely buffered.
// All client faces are PROVISIONAL TB-driven at bring-up except the two
// pin-for-pin real producers, which compose at integration.
module wb_arbiter #(
    // Replicas of the stall flop (§4.7). One per freeze-domain consumer in
    // the composition; 1 standalone. Behaviourally identical for any value.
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

    // Fixed-unit selected faces in (COMBINATIONAL forward; §4.7): each unit
    // drives its face from a 2:1 select over its own two adjacent ranks —
    // the held entry while frozen, the result rank otherwise — so what
    // arrives here is already the entry this cycle owes the port.
    // (packed client-major vectors — client i at [i*W +: W]; the multi-
    // frontend subset has no unpacked-array ports)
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

    // Backward control out (REGISTERED backward; asserted = blocking): the
    // freeze. Every domain member holds its state at the edge ending the
    // cycle on which it reads this high. Replicas are interchangeable —
    // each consumer takes one index.
    output logic [STALL_REPL-1:0]                  wb_stall_q,

    // Stall history out (REGISTERED backward, second rank): "the previous
    // edge was frozen" — the dedup key for the once-per-presentation
    // consumers (ALU branch redirect, reconv_stack; timing_discipline
    // row 17).
    output logic                                   was_frozen_q,

    // Backward control out (COMBINATIONAL client grants; each is ILLEGAL
    // while its face's valid is low — consume-on-take, pure read: the
    // client's own registers advance on it).
    output logic                                   wbr_accept,
    output logic                                   swb_take,
    // The fixed grants are OBSERVABILITY ONLY — no unit consumes them. A
    // fixed unit's ranks advance on the freeze, not on a grant.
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

    // ---- classification (all over registered client state) -----------------
    logic ldst_present;
    logic fixed_present;
    logic div_due;
    logic div_front;
    assign ldst_present  = wbr_valid_q || swb_valid_q;
    assign fixed_present = |fx_valid;
    assign div_due       = dv_valid_q && dv_due_q;
    assign div_front     = dv_valid_q;

    // ---- the §4.7 stall equation: LDST takes the port while a due writeback
    // holds. Never asserted on LDST-vs-LDST (tier 1 vs tier 2 is
    // loser-holds). Consumed one cycle later, out of the replica bank.
    // Kept as a named node (header): the equation, not its replicas, is what
    // a physical assignment targets.
    (* keep = 1, dont_touch = "yes" *) logic wb_stall_d;
    assign wb_stall_d = ldst_present && (fixed_present || div_due);

    // ---- single-winner pick (the lattice) ----------------------------------
    logic w_gather;
    logic w_smem;
    logic [dispatch_pkg::NUM_FIXED-1:0] w_fixed;
    logic w_div;
    assign w_gather = wbr_valid_q;
    assign w_smem   = !wbr_valid_q && swb_valid_q;
    // Input contract: fx_valid is one-hot-or-zero (the §4.3 bitmap
    // guarantee, one due per LOGICAL cycle) — so no priority encode is
    // needed among the fixed clients; the AND-OR below is order-free — each
    // arm is masked by its own winner term. A valid fixed face may coincide
    // with div_due ONLY while wb_stall_q[0]; the lattice resolves that in two
    // cycles (see the header).
    assign w_fixed = !ldst_present ? fx_valid : '0;
    assign w_div   = !ldst_present && !fixed_present && div_front;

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
                |fx_dest[gi*dispatch_pkg::DEST_W +: dispatch_pkg::DEST_W];
        end
    endgenerate
    assign dv_nz = |dv_dest_q;

    // ---- winner field mux, level 1: the fixed-class bundle ------------------
    // The three fixed faces and the divide face merge here, off their own
    // faces under contract-derived one-hots rather than under the lattice, so
    // this node has no dependence on the LDST faces and belongs physically
    // beside the execution units that drive it.
    //
    // SOUNDNESS. `fx_valid` is one-hot-or-zero per logical cycle (the §4.3
    // bitmap contract this module's lattice already rests on), so the three
    // fixed arms never collide. The divide arm is admitted only when no fixed
    // face is valid, which is exactly the only cycle the lattice can grant the
    // divide: `w_div` carries `!fixed_present`, so `w_div` implies
    // `fc_sel_dv`. Whenever the lattice grants fixed unit i, `fc_*` carries
    // face i; whenever it grants the divide, `fc_*` carries the divide face.
    // Level 2 therefore reads `fc_*` under one class winner term and produces
    // the same fields a flat per-client mux would.
    //
    // THE `keep` IS LOAD-BEARING. Without it synthesis folds this select back
    // into the individual arms, every arm's fan-out re-converges on the write
    // port, and the two-level topology — the whole point, since only level 2's
    // arms physically reach the GPRF bank columns — is gone from the netlist.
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

    // ---- winner field mux, level 2: one-hot AND-OR over the three arms ------
    // (the P33 watch cone: these arms' OPERAND_W into the write port — they
    // are the wires that end at the GPRF bank columns).
    logic                               w_fc;
    logic                               win_valid;
    logic [dispatch_pkg::WARP_W-1:0]    win_warp;
    logic [dispatch_pkg::DEST_W-1:0]    win_dest;
    logic [dispatch_pkg::LANES-1:0]     win_mask;
    logic [dispatch_pkg::OPERAND_W-1:0] win_data;

    // The fixed class's winner term. Its two disjuncts are mutually exclusive
    // (`w_div` requires `!fixed_present`), and both are disjoint from
    // `w_gather` / `w_smem` (both require `!ldst_present`).
    assign w_fc = (|w_fixed) || w_div;

    // The write drive's enable: the winner exists AND its destination is
    // architectural — the one-hot AND of each winner term with its arm's
    // pre-computed nonzero bit, still a single AND-OR level.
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

    // ---- GPRF write drive (captured by the banks at this cycle's edge) -----
    assign gw_en   = win_arch;
    assign gw_warp = win_warp;
    assign gw_reg  = win_dest;
    assign gw_mask = win_mask;
    assign gw_data = win_data;

    // ---- committed-decision rank and the stall bank (never frozen) ---------
    // The stall replicas share one D input and are kept from being merged
    // back into a single flop by the attribute on the declaration, so the
    // freeze's fan-out is split at the source. All bits are identical every
    // cycle.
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
