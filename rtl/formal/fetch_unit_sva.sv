// fetch_unit_sva — bound-in checker for fetch_unit (rtl/formal: never
// synthesized; attached by fetch_unit_bind.sv, which is added only to the
// Verilated L1 TB's sources).
//
// EVERYTHING IS STATED AT THE PORT, AND EVERY MODEL IS INDEPENDENT. The
// residency model, the eligibility model, the round-robin scan model and the
// static-prediction model below are deliberately re-derived from spec §4.2 /
// §6.2 / §6.5 / §6.6 rather than read off the unit's own signals, and each is
// written in a different shape from the DUT's (a rotating scan loop where the
// DUT uses a registered priority relation, a population count and an integer
// compare where the DUT uses a bit select, a case where the DUT uses an AND
// chain), so a structural mistake is caught by the diversity rather than
// mirrored by it.
//
// THE FACES THIS UNIT PRESENTS, restated so the properties below can be read
// without the RTL beside them:
//
//   - `im_ren` is the backpressure hold's complement, so a read is accepted on
//     cycles the scan picked nobody. "A warp was picked" is
//     `im_ren && !skip_all_full`, which is what `picked` means here and what
//     the fetch register's valid equals one edge later.
//   - `occ_q`, `dq_oh_q` and `pend_oh_q` are COMMITTED faces, and `hd_pop` is
//     the scheduler's pop pulse. §4.2's capacity gate is evaluated one cycle
//     ahead of the fetch it gates, and the unit gets there by MAINTAINING the
//     quantity `size + inflight` across the edge rather than by reading
//     next-state faces. The eligibility model below captures the committed
//     state at N and states the gate at N+1 as a population count and an
//     integer compare — it checks the threshold arithmetic, not the
//     conservation argument behind it, which is stated and proved in the
//     unit's own header and is exercised end to end by the L1 suite's
//     enrollment ledger.
//   - `arr_taken` / `arr_next_pc` are the arrival rank's verdict on the word
//     that stood in the fetch register LAST cycle, and stand only for a word
//     that was live and new there.
//
// The properties an L1 rung owes at this boundary, in the order they appear:
// the producer contracts on the registered one-hots, the pick's scan identity,
// the skip/fetch partition and the hold's guard, the redirect's shadow clear
// and doom, the one registered edge between decision and fetch register,
// eligibility, residency, resume PCs, and the static prediction map.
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

    input logic [NUM_WARPS-1:0]               deact_oh_q,

    input logic                               rdr_valid_q,
    input logic [NUM_WARPS-1:0]               rdr_oh_q,
    input logic [31:0]                        rdr_tgt_q,
    input logic [NUM_WARPS-1:0]               rdz_clear,

    input logic                               busy_q,
    input logic [NUM_WARPS-1:0]               dq_oh_q,
    input logic [NUM_WARPS-1:0]               pend_oh_q,
    input logic [NUM_WARPS-1:0][IB_DEPTH-1:0] occ_q,
    input logic [NUM_WARPS-1:0]               hd_pop,

    input logic                               fd_valid_q,
    input logic [NUM_WARPS-1:0]               fd_oh_q,
    input logic [WARP_W-1:0]                  fd_warp_q,
    input logic [31:0]                        fd_pc_q,
    input logic                               fd_live,

    input logic                               im_ren,
    input logic [$clog2(IMEM_WORDS)-1:0]      im_raddr,
    input logic [31:0]                        im_rdata_q,

    input logic [NUM_WARPS-1:0]               active_q,
    input logic                               all_inactive,
    input logic                               skip_backpressure,
    input logic                               skip_all_full,
    input logic                               arr_taken,
    input logic [31:0]                        arr_next_pc,

    // ---- internal state, connected by the bind (not ports of the unit) ----
    // The round-robin pointer and the priority relation the reshaped pick
    // reads in place of scanning it; the relation is pinned to the pointer
    // below, so the scan identity can be stated against the pointer alone.
    input logic [WARP_W-1:0]                  rr_q,
    input logic [NUM_WARPS-1:0]               sel_oh,
    input logic [NUM_WARPS-1:0]               elig_q,
    // §4.2's direction verdict, decoded at the image's own edge one cycle
    // ahead of the word it describes.
    input logic                               arr_taken_raw_q
);

    localparam int unsigned AW = $clog2(IMEM_WORDS);
    localparam logic [NUM_WARPS-1:0] ONE_SEL = {{(NUM_WARPS-1){1'b0}}, 1'b1};

    // History depth guard: the properties that look two cycles back are only
    // meaningful once two cycles have elapsed since reset.
    logic [1:0] age_q;
    always_ff @(posedge clk) begin
        if (!rst_n)              age_q <= 2'd0;
        else if (age_q != 2'd3)  age_q <= age_q + 2'd1;
    end
    logic aged;
    assign aged = (age_q == 2'd3);

    // ---- the boundary's derived terms, restated at the port ----------------
    logic [NUM_WARPS-1:0] rdr_oh_p_q;
    logic [NUM_WARPS-1:0] deact_oh_p_q;
    logic [NUM_WARPS-1:0] kill_win_c;
    logic doomed_rdr_c;
    logic hold_c;
    logic picked_c;
    // The hold one cycle back, read by both the eligibility model (the fetch
    // term) and the arrival rank's qualifier.
    logic hold_p_q;
    // The two-cycle transient window, re-derived here rather than read out of
    // the unit: a warp whose redirect or retirement stands is not masked out
    // of the pick (the pick's inputs were committed before the transient was
    // known), so BOTH the word already standing and the word that cycle's
    // fetch may still issue have to be retired.
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            rdr_oh_p_q   <= '0;
            deact_oh_p_q <= '0;
        end else begin
            rdr_oh_p_q   <= rdr_oh_q;
            deact_oh_p_q <= deact_oh_q;
        end
    end
    assign kill_win_c   = rdr_oh_q | rdr_oh_p_q | deact_oh_q | deact_oh_p_q;
    assign doomed_rdr_c = fd_valid_q && (|(fd_oh_q & kill_win_c));
    assign hold_c       = busy_q && fd_live;
    assign picked_c     = im_ren && !skip_all_full;

    always_ff @(posedge clk) begin
        if (!rst_n) hold_p_q <= 1'b0;
        else        hold_p_q <= hold_c;
    end

    // =======================================================================
    // The producer contracts on the registered faces (§3.4's port contract)
    // =======================================================================

    // The two transients that mask the scan arrive merged. If the merge were
    // wrong the unit would fetch a warp the machine has just redirected or
    // retired, and nothing else in this file would notice.
    p_rdr_valid_matches_oh: assert property (@(posedge clk) disable iff (!rst_n)
        rdr_valid_q == (|rdr_oh_q));
    p_rdr_onehot0: assert property (@(posedge clk) disable iff (!rst_n)
        $onehot0(rdr_oh_q));
    p_deact_onehot0: assert property (@(posedge clk) disable iff (!rst_n)
        $onehot0(deact_oh_q));
    // Decode's two in-flight exports: one bit or none each (all-zero counts no
    // warp in that slot).
    p_dq_onehot0: assert property (@(posedge clk) disable iff (!rst_n)
        $onehot0(dq_oh_q));
    p_pend_onehot0: assert property (@(posedge clk) disable iff (!rst_n)
        $onehot0(pend_oh_q));
    // The pending slot's warp is meaningful only while the slot is occupied.
    p_pend_needs_busy: assert property (@(posedge clk) disable iff (!rst_n)
        !busy_q |-> (pend_oh_q == '0));
    // A pop takes the head of a warp's buffer, so that warp must have one.
    // Crediting a pop against an empty warp would hand the gate an entry that
    // never existed.
    p_pop_only_on_an_occupied_warp: assert property (@(posedge clk) disable iff (!rst_n)
        (hd_pop & ~occ_head) == '0);

    // ---- the fetch register's one-hot is its binary twin -------------------
    // The eligibility gate, the dooms and the arrival rank all read the
    // one-hot; every cycle-level claim rests on the two meaning the same
    // thing.
    logic [NUM_WARPS-1:0] fd_oh_model;
    always_comb begin
        for (int unsigned w = 0; w < NUM_WARPS; w++) begin
            fd_oh_model[w] = fd_valid_q && (fd_warp_q == WARP_W'(w));
        end
    end
    p_fd_onehot_is_its_binary_twin: assert property (@(posedge clk) disable iff (!rst_n)
        fd_oh_q == fd_oh_model);

    // ---- the priority relation is the pointer's scan order -----------------
    // The pick reads `pblk_q[w]`, a REDUCTION of "somebody eligible precedes
    // me" that was committed at the previous edge. The model below computes
    // each warp's scan POSITION by rotation and compares positions, which is
    // the definition §4.2's scan is stated in, and the reduction over it is
    // then compared against the partials outright — a divergence would make
    // the pick answer a scan order the pointer never had.
    logic [NUM_WARPS-1:0][NUM_WARPS-1:0] prio_model;
    always_comb begin
        int unsigned pos [NUM_WARPS];
        int unsigned rr_i;
        rr_i = 32'(rr_q);
        for (int unsigned x = 0; x < NUM_WARPS; x++) begin
            pos[x] = (x + NUM_WARPS - rr_i) % NUM_WARPS;
        end
        for (int unsigned w = 0; w < NUM_WARPS; w++) begin
            for (int unsigned v = 0; v < NUM_WARPS; v++) begin
                prio_model[w][v] = (pos[v] < pos[w]);
            end
        end
    end
    // The pick's precomputed partials are not read here; the pick they feed is.
    // `pblk_q[w]` is consumed ONLY as `elig_q[w] && !|pblk_q[w]` on the same
    // cycle, so comparing that expression against the plane covers every way a
    // partial can be wrong and observable, and it does so at the port the rest
    // of the unit reads rather than at an internal the checker would have to
    // be told the width of.
    logic [NUM_WARPS-1:0] mdl_pblk;
    always_comb begin
        for (int unsigned w = 0; w < NUM_WARPS; w++) begin
            mdl_pblk[w] = |(elig_q & prio_model[w]);
        end
    end

    p_pick_partials_match_the_plane: assert property (@(posedge clk) disable iff (!rst_n)
        aged |-> (sel_oh == (elig_q & ~mdl_pblk)));

    // =======================================================================
    // The skip / fetch partition and the hold's guard (§4.2)
    // =======================================================================

    p_skips_exclusive: assert property (@(posedge clk) disable iff (!rst_n)
        !(skip_backpressure && skip_all_full));
    // The read enable is the hold's complement and nothing else: a read
    // accepted with nothing picked lands a word `fd_valid_q` marks absent.
    p_ren_is_hold_complement: assert property (@(posedge clk) disable iff (!rst_n)
        im_ren == !skip_backpressure);
    // The hold's guard: an empty or discarded register is refilled even under
    // backpressure, because there is no word in it to lose.
    p_backpressure_is_live_hold: assert property (@(posedge clk) disable iff (!rst_n)
        skip_backpressure == hold_c);

    // =======================================================================
    // The redirect: the shadow clear and the doomed word (§4.2 point 3, §4.3)
    // =======================================================================

    p_rdz_is_the_redirect_onehot: assert property (@(posedge clk) disable iff (!rst_n)
        rdz_clear == rdr_oh_q);
    // A redirected warp's word standing in the fetch register is dead.
    p_transient_dooms_its_word: assert property (@(posedge clk) disable iff (!rst_n)
        doomed_rdr_c |-> !fd_live);
    // Stated separately for the SECOND cycle of each window, because that is
    // the one the reshaped pick made necessary: the word standing while a
    // warp's redirect or retirement is one cycle old is the word that warp's
    // unmasked pick fetched, and it must not reach decode.
    p_stale_pick_word_is_not_live: assert property (@(posedge clk) disable iff (!rst_n)
        (|(fd_oh_q & (rdr_oh_p_q | deact_oh_p_q))) |-> !fd_live);
    // Liveness is a mask on the valid, never a source of one.
    p_live_implies_valid: assert property (@(posedge clk) disable iff (!rst_n)
        fd_live |-> fd_valid_q);
    p_empty_register_is_not_live: assert property (@(posedge clk) disable iff (!rst_n)
        !fd_valid_q |-> (!fd_live && (fd_oh_q == '0)));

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
    p_hold_retains_word: assert property (@(posedge clk) disable iff (!rst_n)
        $past(hold_c) |-> $stable(im_rdata_q));

    // An unheld cycle's decision is the register one edge later -- exactly
    // one, which is the instruction memory's own read register (§4.1).
    p_edge_loads_decision: assert property (@(posedge clk) disable iff (!rst_n)
        $past(!hold_c) |-> (fd_valid_q == $past(picked_c)));
    p_edge_carries_the_address: assert property (@(posedge clk) disable iff (!rst_n)
        $past(!hold_c && picked_c) |-> (fd_pc_q[AW+1:2] == $past(im_raddr)));

    // =======================================================================
    // The eligibility gate (§4.2), restated ARITHMETICALLY one cycle ahead
    // =======================================================================
    //
    // §4.2 writes the gate as `buf.size() + inflight_to_W + 1 > capacity`, and
    // that is what the model below computes -- a population count and an
    // integer compare. The unit instead reads ONE bit of the occupancy vector,
    // steered by the in-flight count, which is only equivalent because the
    // buffer's valid bits are packed from the head down. Checking the spec's
    // arithmetic against the unit's bit select is therefore a check of that
    // equivalence as well as of the gate.
    //
    // The gate is evaluated on NEXT-cycle state, so the model captures the
    // decode-side faces at the edge and pairs them with the fetch register's
    // ACTUAL next warp -- the three in-flight sources §4.2 counts, read one
    // cycle later where all three are settled facts.

    logic [NUM_WARPS-1:0] act_model_d;
    always_comb begin
        for (int unsigned w = 0; w < NUM_WARPS; w++) begin
            act_model_d[w] = (active_q[w] && !deact_oh_q[w])
                          || (lch_valid && lch_warps[w]);
        end
    end

    logic [NUM_WARPS-1:0] occ_head;
    always_comb begin
        for (int unsigned w = 0; w < NUM_WARPS; w++) begin
            occ_head[w] = occ_q[w][0];
        end
    end

    // The committed state at N, captured so the gate it licenses can be
    // checked at N+1 against the eligibility the unit actually committed.
    logic [NUM_WARPS-1:0][IB_DEPTH-1:0] occ_p_q;
    logic [NUM_WARPS-1:0]               dq_p_q;
    logic [NUM_WARPS-1:0]               pend_p_q;
    logic [NUM_WARPS-1:0]               fdoh_p_q;
    logic [NUM_WARPS-1:0]               pop_p_q;
    logic [NUM_WARPS-1:0]               dead_p_q;
    logic [NUM_WARPS-1:0]               act_p_q;
    logic [NUM_WARPS-1:0]               rdr_p_q;
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            occ_p_q  <= '0;
            dq_p_q   <= '0;
            pend_p_q <= '0;
            fdoh_p_q <= '0;
            pop_p_q  <= '0;
            dead_p_q <= '0;
            act_p_q  <= '0;
            rdr_p_q  <= '0;
        end else begin
            occ_p_q  <= occ_q;
            dq_p_q   <= dq_oh_q;
            pend_p_q <= pend_oh_q;
            fdoh_p_q <= fd_oh_q;
            pop_p_q  <= hd_pop;
            // A word that leaves the fetch register without being enrolled.
            dead_p_q <= fd_oh_q & {NUM_WARPS{!fd_live}};
            act_p_q  <= act_model_d;
            rdr_p_q  <= rdr_oh_q;
        end
    end

    logic [NUM_WARPS-1:0] mdl_elig;
    logic [NUM_WARPS-1:0] mdl_live;
    always_comb begin
        for (int unsigned w = 0; w < NUM_WARPS; w++) begin
            int sz;
            int inflight;
            int s_next;
            // What warp w held everywhere in the front end last cycle, in the
            // spec's own terms: buffer size plus every upstream slot.
            sz       = $countones(occ_p_q[w]);
            inflight = 0;
            if (dq_p_q[w])   inflight++;
            if (pend_p_q[w]) inflight++;
            if (fdoh_p_q[w]) inflight++;
            // What it holds now: the pop and the discarded word have left, and
            // a newly picked word has arrived. `fd_oh_q` one cycle on is the
            // register's actual next state, so the fetch term is read rather
            // than predicted.
            s_next = sz + inflight;
            if (pop_p_q[w])                 s_next--;
            if (dead_p_q[w])                s_next--;
            if (!hold_p_q && fd_oh_q[w])    s_next++;
            // §4.2: ineligible when `buf.size() + inflight_to_W + 1 >
            // capacity`. A redirected warp had all of it flushed at the edge,
            // so its committed state describes nothing.
            mdl_elig[w] = act_p_q[w]
                       && (rdr_p_q[w] || ((s_next + 1) <= int'(IB_DEPTH)));
        end
    end
    // Nothing is applied live: the pick reads eligibility alone, and a warp
    // whose transient is standing is still in this cycle's scan (the word it
    // wins is doomed instead).
    assign mdl_live = mdl_elig;

    p_elig_matches_the_gate: assert property (@(posedge clk) disable iff (!rst_n)
        aged |-> (elig_q == mdl_elig));

    // §4.2: "if an eligible warp is found, the fetch unit reads the
    // instruction BRAM ... if no eligible warp is found in the scan, no fetch
    // occurs that cycle" -- and a decode stall suppresses the fetch outright.
    p_picked_iff_live_warp: assert property (@(posedge clk) disable iff (!rst_n)
        (aged && !hold_c) |-> (picked_c == (|mdl_live)));

    // =======================================================================
    // The scan identity (§4.2), restated as a ROTATING SCAN
    // =======================================================================
    //
    // "Start at the current pointer position and scan forward through warps in
    // round-robin order to find the first eligible warp." Written here as the
    // loop that sentence describes, against the pointer itself.
    logic                 mdl_sel_valid;
    logic [WARP_W-1:0]    mdl_sel_warp;
    always_comb begin
        int unsigned rr_i;
        logic [WARP_W-1:0] idx;
        mdl_sel_valid = 1'b0;
        mdl_sel_warp  = '0;
        rr_i = 32'(rr_q);
        for (int unsigned i = 0; i < NUM_WARPS; i++) begin
            idx = WARP_W'((rr_i + i) % NUM_WARPS);
            if (!mdl_sel_valid && mdl_live[idx]) begin
                mdl_sel_valid = 1'b1;
                mdl_sel_warp  = idx;
            end
        end
    end

    logic              sel_valid_p_q;
    logic [WARP_W-1:0] sel_warp_p_q;
    logic              scan_armed_q;
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            sel_valid_p_q <= 1'b0;
            sel_warp_p_q  <= '0;
            scan_armed_q  <= 1'b0;
        end else begin
            sel_valid_p_q <= mdl_sel_valid;
            sel_warp_p_q  <= mdl_sel_warp;
            scan_armed_q  <= aged && !hold_c;
        end
    end

    // The pick is one-hot or all-zero by construction (the relation is a
    // strict total order, so two live warps cannot both lack a predecessor).
    // Two bits would OR two addresses together on the way to the image, which
    // nothing downstream could distinguish from a plain wrong address.
    p_pick_onehot0: assert property (@(posedge clk) disable iff (!rst_n)
        $onehot0(sel_oh));
    p_pick_matches_the_scan: assert property (@(posedge clk) disable iff (!rst_n)
        aged |-> (sel_oh == (mdl_sel_valid ? (ONE_SEL << mdl_sel_warp) : '0)));

    p_selected_warp_is_the_scan_winner: assert property (@(posedge clk) disable iff (!rst_n)
        (scan_armed_q && fd_valid_q) |-> (fd_warp_q == sel_warp_p_q));
    p_selection_happened_iff_scan_found_one: assert property (@(posedge clk) disable iff (!rst_n)
        scan_armed_q |-> (fd_valid_q == sel_valid_p_q));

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
                end else if (deact_oh_q[w]) begin
                    act_model_q[w] <= 1'b0;
                end
            end
        end
    end

    p_residency_matches_model: assert property (@(posedge clk) disable iff (!rst_n)
        active_q == act_model_q);
    p_all_inactive_is_the_nor: assert property (@(posedge clk) disable iff (!rst_n)
        all_inactive == (active_q == '0));
    p_nothing_picked_while_all_inactive: assert property (@(posedge clk) disable iff (!rst_n)
        all_inactive |-> !picked_c);

    // =======================================================================
    // Where a warp resumes after a launch or a redirect (§6.2 step 4, §4.2
    // point 3)
    // =======================================================================
    //
    // Neither the PC file nor the fetch loop is at this boundary, so the claim
    // is stated where it is observable: the FIRST LIVE word the fetch register
    // presents for a warp after a launch or a redirect must carry that event's
    // PC. A redirect supersedes an earlier pending expectation and a launch
    // supersedes both, which is §4.2's and §6.2's own priority. Discarded
    // words do not clear the expectation -- they were never fetched from the
    // resolved address in the first place.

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
                end else if (rdr_oh_q[w]) begin
                    exp_valid_q[w] <= 1'b1;
                    exp_pc_q[w]    <= rdr_tgt_q;
                end else if (fd_live && (fd_warp_q == WARP_W'(w))) begin
                    exp_valid_q[w] <= 1'b0;
                end
            end
        end
    end

    p_resume_pc_after_launch_or_redirect: assert property (@(posedge clk) disable iff (!rst_n)
        (fd_live && exp_valid_q[fd_warp_q])
            |-> (fd_pc_q == exp_pc_q[fd_warp_q]));

    // =======================================================================
    // The static prediction map (§4.2), on the arrival rank's verdict
    // =======================================================================
    //
    // Re-derived as a case over the opcode, with the reserved BRANCH funct3
    // values excluded by an explicit legal-set membership rather than by two
    // inequalities. A reserved encoding is INVALID (§2.1), not a branch, and
    // therefore falls through however its sign bit is set.
    //
    // The verdict describes the word that stood in the fetch register LAST
    // cycle, and stands only when that word was LIVE and NEW there -- a held
    // word's arrival is captured once, so the verdict does not repeat.

    logic        mdl_is_branch;
    logic        mdl_is_jal;
    logic        mdl_taken;
    logic [31:0] mdl_imm_b;
    logic [31:0] mdl_imm_j;
    logic [31:0] mdl_next;
    logic [31:0] prev_word;
    logic [31:0] prev_pc;
    logic        arr_stands;

    // The word and sideband the fetch register held LAST cycle, and whether
    // that word was live and NEW there -- the arrival rank's own qualifier,
    // restated from the boundary rather than read out of the unit.
    logic        live_p_q;
    logic        hold_p2_q;
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            live_p_q  <= 1'b0;
            hold_p2_q <= 1'b0;
            prev_word <= '0;
            prev_pc   <= '0;
        end else begin
            live_p_q  <= fd_live;
            hold_p2_q <= hold_p_q;
            prev_word <= im_rdata_q;
            prev_pc   <= fd_pc_q;
        end
    end

    assign arr_stands = aged && live_p_q && !hold_p2_q;

    always_comb begin
        mdl_is_branch = 1'b0;
        mdl_is_jal    = 1'b0;
        case (prev_word[6:0])
            7'b1101111: mdl_is_jal    = 1'b1;
            7'b1100011: mdl_is_branch = (prev_word[14:12] inside {3'd0, 3'd1,
                                                                  3'd4, 3'd5,
                                                                  3'd6, 3'd7});
            default: begin
                mdl_is_branch = 1'b0;
                mdl_is_jal    = 1'b0;
            end
        endcase
    end

    assign mdl_imm_b = {{19{prev_word[31]}}, prev_word[31], prev_word[7],
                        prev_word[30:25], prev_word[11:8], 1'b0};
    assign mdl_imm_j = {{11{prev_word[31]}}, prev_word[31], prev_word[19:12],
                        prev_word[20], prev_word[30:21], 1'b0};
    assign mdl_taken = mdl_is_jal || (mdl_is_branch && prev_word[31]);
    assign mdl_next  = !mdl_taken ? (prev_pc + 32'd4)
                     : mdl_is_jal ? (prev_pc + mdl_imm_j)
                                  : (prev_pc + mdl_imm_b);

    // THE PRE-DECODED DIRECTION BIT IS PINNED TO THE WORD ITSELF. It is
    // decoded from `im_rdata_q` a cycle before the same map could be applied
    // to `arr_word_q`, so the two are the same function of the same bits at
    // different ranks and a divergence between them would steer the PC file
    // somewhere the exported verdict never claimed. `mdl_taken` here is this
    // checker's own decode of the word that stood last cycle, so the pin is a
    // comparison against an independent map rather than against the unit's.
    p_taken_bit_matches_the_word: assert property (@(posedge clk) disable iff (!rst_n)
        aged |-> (arr_taken_raw_q == mdl_taken));

    p_verdict_matches_model: assert property (@(posedge clk) disable iff (!rst_n)
        arr_stands |-> ((arr_taken == mdl_taken) && (arr_next_pc == mdl_next)));
    p_verdict_inert_without_a_new_live_word: assert property (@(posedge clk) disable iff (!rst_n)
        (aged && !arr_stands) |-> !arr_taken);

    // =======================================================================
    // X-discipline on the committed face
    // =======================================================================
    // Vacuous under Verilator's 2-state runtime (the x-assign 0/unique
    // double-run is the sim-side X gate); meaningful once a 4-state tool
    // consumes this file.
    p_face_no_x: assert property (@(posedge clk) disable iff (!rst_n)
        fd_valid_q |-> !$isunknown({fd_warp_q, fd_pc_q}));
    p_control_no_x: assert property (@(posedge clk) disable iff (!rst_n)
        !$isunknown({im_ren, rdz_clear, active_q, all_inactive, fd_live,
                     skip_backpressure, skip_all_full}));

    // =======================================================================
    // Anti-vacuity: the states every property above has to be reached in
    // =======================================================================
    c_picked:           cover property (@(posedge clk) disable iff (!rst_n) picked_c);
    c_read_with_no_pick: cover property (@(posedge clk) disable iff (!rst_n)
                                        im_ren && skip_all_full);
    c_hold:             cover property (@(posedge clk) disable iff (!rst_n) hold_c);
    c_skip_all_full:    cover property (@(posedge clk) disable iff (!rst_n) skip_all_full);
    c_doomed_rdr:       cover property (@(posedge clk) disable iff (!rst_n) doomed_rdr_c);
    c_doomed_spec:      cover property (@(posedge clk) disable iff (!rst_n)
                                        fd_valid_q && !fd_live && !doomed_rdr_c);
    c_redirect_on_hold: cover property (@(posedge clk) disable iff (!rst_n)
                                        rdr_valid_q && busy_q && fd_valid_q);
    c_launch:           cover property (@(posedge clk) disable iff (!rst_n)
                                        lch_valid && (lch_warps != '0));
    c_deact:            cover property (@(posedge clk) disable iff (!rst_n)
                                        |deact_oh_q);
    c_pop:              cover property (@(posedge clk) disable iff (!rst_n) |hd_pop);
    c_dead_credit:      cover property (@(posedge clk) disable iff (!rst_n)
                                        fd_valid_q && !fd_live && !doomed_rdr_c);
    c_pop_and_dead:     cover property (@(posedge clk) disable iff (!rst_n)
                                        fd_valid_q && !fd_live && |(hd_pop & fd_oh_q));
    c_predict_taken:    cover property (@(posedge clk) disable iff (!rst_n) arr_taken);
    c_all_inactive:     cover property (@(posedge clk) disable iff (!rst_n) all_inactive);

endmodule
