// fetch_unit_sva — bound-in checker for fetch_unit (rtl/formal: never
// synthesized; attached by fetch_unit_bind.sv, which is added only to the
// Verilated L1 TB's sources).
//
// EVERYTHING IS STATED AT THE PORT, AND EVERY MODEL IS INDEPENDENT. The
// residency model, the static-prediction model and the fetch->decode edge
// model below are deliberately re-derived from spec §4.2 / §6.2 / §6.5 / §6.6
// rather than read off the unit's own signals, and each is written in a
// different shape from the DUT's (a loop where the DUT uses a per-warp
// generate, a case where the DUT uses an AND chain), so a structural mistake
// is caught by the diversity rather than mirrored by it.
//
// The properties an L1 rung owes at this boundary, in the order they appear:
// the skip/fetch partition, the backpressure hold's guard and the in-flight
// accounting's unreachable arm, the redirect's shadow clear, the one
// registered edge between decision and fetch register, residency, and the
// static prediction map.
//
// There is no SymbiYosys tier in this tree yet (rtl/CLAUDE.md's tier 2 lists
// the property runs as planned), so these properties run under Verilator's
// `--assert` in both X modes with the L1 TB driving them. The `cover`
// statements below name the states the assertions must actually be reached in;
// they are the anti-vacuity record for whichever engine consumes this file.
module fetch_unit_sva
    import issue_pkg::*;
#(
    parameter int unsigned IB_DEPTH   = 3,
    parameter int unsigned IMEM_WORDS = 2048
) (
    input logic                               clk,
    input logic                               rst_n,

    input logic                               lch_valid,
    input logic [31:0]                        lch_pc,
    input logic [NUM_WARPS-1:0]               lch_warps,

    input logic                               deact_valid_q,
    input logic [WARP_W-1:0]                  deact_warp_q,

    input logic                               rdr_valid,
    input logic [WARP_W-1:0]                  rdr_warp,
    input logic [31:0]                        rdr_target,
    input logic [NUM_WARPS-1:0]               rdz_clear,

    input logic                               busy_q,
    input logic [NUM_WARPS-1:0]               pend_oh_q,
    input logic [NUM_WARPS-1:0][IB_DEPTH-1:0] occ_q,

    input logic                               fd_valid_q,
    input logic [WARP_W-1:0]                  fd_warp_q,
    input logic [31:0]                        fd_pc_q,

    input logic                               im_ren,
    input logic [$clog2(IMEM_WORDS)-1:0]      im_raddr,
    input logic [31:0]                        im_rdata_q,

    input logic [NUM_WARPS-1:0]               active_q,
    input logic                               all_inactive,
    input logic                               skip_backpressure,
    input logic                               skip_all_full,
    input logic                               pd_taken,
    input logic [31:0]                        pd_next_pc,

    // ---- internal state, connected by the bind (not ports of the unit) ----
    // The three redundant encodings the reshaped pick reads in place of the
    // binary state they duplicate; each is pinned to its twin below.
    input logic [WARP_W-1:0]                  rr_q,
    input logic [NUM_WARPS-1:0]               rr_mask_q,
    input logic [NUM_WARPS-1:0]               fd_oh_q
);

    localparam int unsigned AW = $clog2(IMEM_WORDS);
    localparam logic [NUM_WARPS-1:0] ONE_W = {{(NUM_WARPS-1){1'b0}}, 1'b1};

    // ---- the two transients, restated at the port --------------------------
    // §4.2 point 3: the redirected warp's word standing in the fetch register
    // is dead. §4.2's backpressure: the hold protects an UNCONSUMED word, so
    // it applies only when the register holds a live one.
    logic doomed_c;
    logic hold_c;
    assign doomed_c = fd_valid_q && rdr_valid && (rdr_warp == fd_warp_q);
    assign hold_c   = fd_valid_q && !doomed_c && busy_q;

    // ---- the redundant encodings never disagree with their binary twins ----
    // The scan reads `rr_mask_q` instead of rotating by `rr_q`, and the
    // eligibility gate and the address candidates read `fd_oh_q` instead of
    // decoding `fd_warp_q`; decode's `pend_oh_q` stands in for a binary warp
    // index the same way. The unit's cycle-exactness argument rests on each
    // pair meaning the same thing every cycle, so each is asserted outright.
    logic [NUM_WARPS-1:0] fd_oh_model;
    logic [NUM_WARPS-1:0] rr_mask_model;
    always_comb begin
        for (int unsigned w = 0; w < NUM_WARPS; w++) begin
            fd_oh_model[w]   = fd_valid_q && (fd_warp_q == WARP_W'(w));
            rr_mask_model[w] = (WARP_W'(w) >= rr_q);
        end
    end

    p_fd_onehot_is_its_binary_twin: assert property (@(posedge clk) disable iff (!rst_n)
        fd_oh_q == fd_oh_model);
    p_rr_mask_is_at_or_past_the_pointer: assert property (@(posedge clk) disable iff (!rst_n)
        rr_mask_q == rr_mask_model);
    // The producer contract on the one-hot export: one bit or none. (Under
    // `busy_q` the real producer always sets exactly one; a driver presenting
    // none counts no warp in the slot, which is legal at this face.)
    p_pend_onehot0: assert property (@(posedge clk) disable iff (!rst_n)
        $onehot0(pend_oh_q));

    // =======================================================================
    // The skip / fetch partition (§4.2)
    // =======================================================================

    // A cycle either fetches or skips, and the two skip reasons name disjoint
    // causes: `fetch_skip_backpressure` is the decode stall, `fetch_skip_all_full`
    // is a scan that found no eligible warp.
    p_skips_exclusive: assert property (@(posedge clk) disable iff (!rst_n)
        !(skip_backpressure && skip_all_full));
    p_ren_is_skip_complement: assert property (@(posedge clk) disable iff (!rst_n)
        im_ren == !(skip_backpressure || skip_all_full));

    // The hold's guard: an empty or doomed register is refilled even under
    // backpressure, because there is no word in it to lose.
    p_backpressure_is_live_hold: assert property (@(posedge clk) disable iff (!rst_n)
        skip_backpressure == hold_c);

    // §4.2's in-flight accounting reaches two only when decode's pending entry
    // AND a live fetch register both name one warp — which IS the hold, and a
    // hold never fetches. The arm therefore decides nothing, in this
    // implementation and in the contract alike.
    p_inflight_two_never_fetches: assert property (@(posedge clk) disable iff (!rst_n)
        (busy_q && fd_valid_q && !doomed_c) |-> !im_ren);

    // =======================================================================
    // The redirect's shadow clear (§4.2 point 3, §4.3)
    // =======================================================================

    p_rdz_onehot0: assert property (@(posedge clk) disable iff (!rst_n)
        $onehot0(rdz_clear));
    p_rdz_zero_iff_no_redirect: assert property (@(posedge clk) disable iff (!rst_n)
        (rdz_clear == '0) == !rdr_valid);
    p_rdz_names_the_redirected_warp: assert property (@(posedge clk) disable iff (!rst_n)
        rdr_valid |-> (rdz_clear == (ONE_W << rdr_warp)));

    // =======================================================================
    // ONE registered edge between the decision and the fetch register (§4.2)
    // =======================================================================

    // A held cycle changes nothing: the sideband and (through `im_ren`) the
    // word are both retained, so nothing is lost and nothing is enrolled
    // twice. In particular `fd_valid_q` cannot RISE on a hold cycle -- a hold
    // only exists when it is already high.
    p_hold_retains_face: assert property (@(posedge clk) disable iff (!rst_n)
        $past(hold_c) |-> ($stable(fd_valid_q) && $stable(fd_warp_q)
                           && $stable(fd_pc_q)));
    p_hold_no_rise: assert property (@(posedge clk) disable iff (!rst_n)
        $past(hold_c) |-> !$rose(fd_valid_q));

    // An unheld cycle's decision is the register one edge later -- exactly
    // one, which is the instruction memory's own read register (§4.1).
    p_edge_loads_decision: assert property (@(posedge clk) disable iff (!rst_n)
        $past(!hold_c) |-> (fd_valid_q == $past(im_ren)));
    p_edge_carries_the_address: assert property (@(posedge clk) disable iff (!rst_n)
        $past(!hold_c && im_ren) |-> (fd_pc_q[AW+1:2] == $past(im_raddr)));

    // ---- what the previous cycle's scan was allowed to pick ---------------
    // Shadow copies of the previous cycle's eligibility terms, so the warp the
    // register now names can be checked against the state that selected it.
    logic [NUM_WARPS-1:0] act_eff_prev_q;
    logic [NUM_WARPS-1:0] rdr_oh_prev_q;
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            act_eff_prev_q <= '0;
            rdr_oh_prev_q  <= '0;
        end else begin
            act_eff_prev_q <= active_q
                            & ~(deact_valid_q ? (ONE_W << deact_warp_q) : '0);
            rdr_oh_prev_q  <= rdr_valid ? (ONE_W << rdr_warp) : '0;
        end
    end

    // §6.5: "an inactive warp is excluded from fetch round-robin" -- including
    // the warp retiring on this very cycle, whose residency bit has not
    // committed yet.
    p_inactive_warp_never_selected: assert property (@(posedge clk) disable iff (!rst_n)
        ($past(!hold_c && im_ren) && fd_valid_q) |-> act_eff_prev_q[fd_warp_q]);

    // §4.2 point 4: the redirected warp resumes on the NEXT round-robin slot,
    // so it cannot be the warp a same-cycle scan picked.
    p_redirected_warp_never_selected: assert property (@(posedge clk) disable iff (!rst_n)
        ($past(!hold_c && im_ren) && fd_valid_q) |-> !rdr_oh_prev_q[fd_warp_q]);

    // =======================================================================
    // The eligibility gate (§4.2), restated ARITHMETICALLY
    // =======================================================================
    //
    // §4.2 writes the gate as `buf.size() + inflight_to_W + 1 > capacity`, and
    // that is what the model below computes -- a population count and an
    // integer compare. The unit instead reads ONE bit of the occupancy vector,
    // steered by the in-flight count, which is only equivalent because the
    // buffer's valid bits are packed from the head down. Checking the spec's
    // arithmetic against the unit's bit select is therefore a check of that
    // equivalence as well as of the gate.
    logic [NUM_WARPS-1:0] mdl_elig;
    always_comb begin
        for (int unsigned w = 0; w < NUM_WARPS; w++) begin
            int unsigned size;
            int unsigned inflight;
            logic        act_eff;
            size     = $countones(occ_q[w]);
            inflight = 0;
            if (busy_q && pend_oh_q[w])                            inflight++;
            if (fd_valid_q && !doomed_c && (fd_warp_q == WARP_W'(w))) inflight++;
            act_eff  = active_q[w] && !(deact_valid_q && (deact_warp_q == WARP_W'(w)));
            mdl_elig[w] = act_eff
                       && ((size + inflight + 1) <= IB_DEPTH)
                       && !(rdr_valid && (rdr_warp == WARP_W'(w)));
        end
    end

    // §4.2: "if an eligible warp is found, the fetch unit reads the
    // instruction BRAM ... if no eligible warp is found in the scan, no fetch
    // occurs that cycle" -- and a decode stall suppresses the fetch outright.
    p_fetch_iff_eligible: assert property (@(posedge clk) disable iff (!rst_n)
        !hold_c |-> (im_ren == (|mdl_elig)));

    logic [NUM_WARPS-1:0] mdl_elig_prev_q;
    always_ff @(posedge clk) begin
        if (!rst_n) mdl_elig_prev_q <= '0;
        else        mdl_elig_prev_q <= mdl_elig;
    end
    p_selected_warp_was_eligible: assert property (@(posedge clk) disable iff (!rst_n)
        ($past(!hold_c && im_ren) && fd_valid_q) |-> mdl_elig_prev_q[fd_warp_q]);

    // =======================================================================
    // Residency (§6.2 step 4, §6.5, §6.6)
    // =======================================================================

    // An independent model, written as a loop over warps: reset all-inactive,
    // launch sets, retirement clears, launch wins a tie.
    logic [NUM_WARPS-1:0] act_model_q;
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            act_model_q <= '0;
        end else begin
            for (int unsigned w = 0; w < NUM_WARPS; w++) begin
                if (lch_valid && lch_warps[w]) begin
                    act_model_q[w] <= 1'b1;
                end else if (deact_valid_q && (deact_warp_q == WARP_W'(w))) begin
                    act_model_q[w] <= 1'b0;
                end
            end
        end
    end

    p_residency_matches_model: assert property (@(posedge clk) disable iff (!rst_n)
        active_q == act_model_q);

    // =======================================================================
    // Where a warp resumes after a launch or a redirect (§6.2 step 4, §4.2
    // point 3)
    // =======================================================================
    //
    // Neither the PC file nor the address bypass is at this boundary, so the
    // claim is stated where it is observable: the FIRST word the fetch
    // register presents for a warp after a launch or a redirect must carry
    // that event's PC. A redirect supersedes an earlier pending expectation
    // and a launch supersedes both, which is §4.2's and §6.2's own priority.
    logic loaded_q;
    always_ff @(posedge clk) begin
        if (!rst_n) loaded_q <= 1'b0;
        else        loaded_q <= !hold_c && im_ren;
    end

    logic [NUM_WARPS-1:0] exp_valid_q;
    logic [31:0]          exp_pc_q [NUM_WARPS];
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            exp_valid_q <= '0;
        end else begin
            for (int unsigned w = 0; w < NUM_WARPS; w++) begin
                if (lch_valid && lch_warps[w]) begin
                    exp_valid_q[w] <= 1'b1;
                    exp_pc_q[w]    <= lch_pc;
                end else if (rdr_valid && (rdr_warp == WARP_W'(w))) begin
                    exp_valid_q[w] <= 1'b1;
                    exp_pc_q[w]    <= rdr_target;
                end else if (loaded_q && fd_valid_q && (fd_warp_q == WARP_W'(w))) begin
                    exp_valid_q[w] <= 1'b0;
                end
            end
        end
    end

    p_resume_pc_after_launch_or_redirect: assert property (@(posedge clk) disable iff (!rst_n)
        (loaded_q && fd_valid_q && exp_valid_q[fd_warp_q])
            |-> (fd_pc_q == exp_pc_q[fd_warp_q]));
    p_all_inactive_is_the_nor: assert property (@(posedge clk) disable iff (!rst_n)
        all_inactive == (active_q == '0));
    p_nothing_fetched_while_all_inactive: assert property (@(posedge clk) disable iff (!rst_n)
        all_inactive |-> !im_ren);

    // =======================================================================
    // The static prediction map (§4.2)
    // =======================================================================
    //
    // Re-derived as a case over the opcode, with the reserved BRANCH funct3
    // values excluded by an explicit legal-set membership rather than by two
    // inequalities. A reserved encoding is INVALID (§2.1), not a branch, and
    // therefore falls through however its sign bit is set.
    logic        mdl_is_branch;
    logic        mdl_is_jal;
    logic        mdl_taken;
    logic [31:0] mdl_imm_b;
    logic [31:0] mdl_imm_j;
    logic [31:0] mdl_next;

    always_comb begin
        mdl_is_branch = 1'b0;
        mdl_is_jal    = 1'b0;
        case (im_rdata_q[6:0])
            7'b1101111: mdl_is_jal    = 1'b1;
            7'b1100011: mdl_is_branch = (im_rdata_q[14:12] inside {3'd0, 3'd1,
                                                                   3'd4, 3'd5,
                                                                   3'd6, 3'd7});
            default: begin
                mdl_is_branch = 1'b0;
                mdl_is_jal    = 1'b0;
            end
        endcase
    end

    assign mdl_imm_b = {{19{im_rdata_q[31]}}, im_rdata_q[31], im_rdata_q[7],
                        im_rdata_q[30:25], im_rdata_q[11:8], 1'b0};
    assign mdl_imm_j = {{11{im_rdata_q[31]}}, im_rdata_q[31], im_rdata_q[19:12],
                        im_rdata_q[20], im_rdata_q[30:21], 1'b0};
    assign mdl_taken = mdl_is_jal || (mdl_is_branch && im_rdata_q[31]);
    assign mdl_next  = !mdl_taken ? (fd_pc_q + 32'd4)
                     : mdl_is_jal ? (fd_pc_q + mdl_imm_j)
                                  : (fd_pc_q + mdl_imm_b);

    p_prediction_matches_model: assert property (@(posedge clk) disable iff (!rst_n)
        fd_valid_q |-> ((pd_taken == mdl_taken) && (pd_next_pc == mdl_next)));

    // =======================================================================
    // X-discipline on the committed face
    // =======================================================================
    // Vacuous under Verilator's 2-state runtime (the x-assign 0/unique
    // double-run is the sim-side X gate); meaningful once a 4-state tool
    // consumes this file.
    p_face_no_x: assert property (@(posedge clk) disable iff (!rst_n)
        fd_valid_q |-> !$isunknown({fd_warp_q, fd_pc_q}));
    p_control_no_x: assert property (@(posedge clk) disable iff (!rst_n)
        !$isunknown({im_ren, rdz_clear, active_q, all_inactive,
                     skip_backpressure, skip_all_full}));

    // =======================================================================
    // Anti-vacuity: the states every property above has to be reached in
    // =======================================================================
    c_fetch:            cover property (@(posedge clk) disable iff (!rst_n) im_ren);
    c_hold:             cover property (@(posedge clk) disable iff (!rst_n) hold_c);
    c_skip_all_full:    cover property (@(posedge clk) disable iff (!rst_n) skip_all_full);
    c_doomed:           cover property (@(posedge clk) disable iff (!rst_n) doomed_c);
    c_redirect_on_hold: cover property (@(posedge clk) disable iff (!rst_n)
                                        rdr_valid && busy_q && fd_valid_q);
    c_launch:           cover property (@(posedge clk) disable iff (!rst_n)
                                        lch_valid && (lch_warps != '0));
    c_deact:            cover property (@(posedge clk) disable iff (!rst_n) deact_valid_q);
    c_predict_taken:    cover property (@(posedge clk) disable iff (!rst_n)
                                        fd_valid_q && pd_taken);
    c_all_inactive:     cover property (@(posedge clk) disable iff (!rst_n) all_inactive);

endmodule
