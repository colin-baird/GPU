// smem_conflict_drain_sva — bound-in checker for smem_conflict_drain
// (rtl/formal: never synthesized; attached by smem_conflict_drain_bind.sv,
// which is added only to the Verilated TB sources).
//
// NO CLOCK, BY CONSTRUCTION. The unit is a pure combinational function of
// (residual, lane_word, lane_oob) — the consumer owns the register that makes
// it a drain. There is therefore no clock in scope to bind to and no `posedge`
// for a concurrent property to sample on, so every obligation below is an
// IMMEDIATE assertion evaluated with the function's own settling. That is the
// right shape for the claim as well as the only available one: what the unit
// owes is a property of each evaluation in isolation, not of a sequence.
//
// p_* are the unit's obligations; c_* are reachability covers that say the
// stimulus actually reached the merge, the deferral, the out-of-range and the
// bank-parallel corners rather than idling past them. There are no a_*
// assumptions: the cell constrains its driver in no way at all — `lane_oob` in
// particular is an INPUT it only routes, so a mask that disagrees with the
// words is legal here and the obligations below hold under it — and an
// ALL-ZERO residual is a legal input, which the consumer presents on every idle
// cycle and for which every output must read zero. Assuming a non-empty
// residual would be an over-constraint that the consumer's own TB would then
// trip over.
//
// ---------------------------------------------------------------------
// TWO DERIVATIONS, NEITHER OF THEM THE UNIT'S
//
// The unit computes its step from two lower-triangular relation matrices over
// lane pairs, and publishes NO elected word — naming a word by an elected index
// is the muxing shape its routing exists to avoid. Both derivations here are
// therefore structurally unlike it, and unlike each other:
//
//   1. THE RULE, swept backwards. exp_* is a DESCENDING sweep whose writes
//      overwrite, so the surviving entry per bank is the lowest-indexed
//      residual lane — the structural opposite of a lower-triangular "no lower
//      lane blocks me" test. A shared off-by-one in a sweep direction is what
//      that buys: the two agree only if spec §5.7's rule ("each bank takes the
//      LOWEST-INDEXED residual lane that maps to it") is what both implement.
//   2. THE COHORT, read back off the ports. coh_* recovers what the unit
//      actually did from `serve` alone: the lowest lane the unit retired on a
//      bank, and that lane's word. Because every lane retiring on a bank
//      carries the elected word and the leader is the lowest residual lane of
//      its bank, the lowest SERVED lane on a bank IS the leader — so coh_lane
//      is the elected index and coh_word the elected word, recovered without
//      the unit having published either. bank_row and bank_oob are then checked
//      against that recovery as well as against the rule, which is what makes
//      "one distinct word per selected bank" a port-only statement rather than
//      a restatement of the model.
//
// The per-bank and per-lane obligations are folded into flags and asserted
// once, with the offending index captured, rather than asserted inside the
// loops: an immediate assertion in an unrolled loop has no distinct name to
// report under.
module smem_conflict_drain_sva (
    input logic [smem_pkg::LANES-1:0]                        residual,
    input logic [smem_pkg::LANES*smem_pkg::WORD_IDX_W-1:0]   lane_word,
    input logic [smem_pkg::LANES-1:0]                        lane_oob,
    input logic [smem_pkg::LANES-1:0]                        serve,
    input logic [smem_pkg::BANKS-1:0]                        bank_sel,
    input logic [smem_pkg::BANKS*smem_pkg::BANK_ROW_W-1:0]   bank_row,
    input logic [smem_pkg::BANKS-1:0]                        bank_oob
);

    localparam int LANES  = smem_pkg::LANES;
    localparam int BANKS  = smem_pkg::BANKS;
    localparam int WORD_W = smem_pkg::WORD_IDX_W;
    localparam int SEL_W  = smem_pkg::BANK_SEL_W;
    localparam int ROW_W  = smem_pkg::BANK_ROW_W;
    localparam int LANE_W = smem_pkg::LANE_W;

    logic [WORD_W-1:0] lane_w [LANES];
    logic [SEL_W-1:0]  lane_b [LANES];
    logic [ROW_W-1:0]  out_row [BANKS];

    genvar gl;
    genvar gb;
    generate
    for (gl = 0; gl < LANES; gl++) begin : g_lane
        assign lane_w[gl] = lane_word[gl*WORD_W +: WORD_W];
        assign lane_b[gl] = lane_w[gl][SEL_W-1:0];
    end
    for (gb = 0; gb < BANKS; gb++) begin : g_bank
        assign out_row[gb] = bank_row[gb*ROW_W +: ROW_W];
    end
    endgenerate

    // Derivation 1: the rule, swept backwards.
    logic [BANKS-1:0]  exp_sel;
    logic [LANES-1:0]  exp_serve;
    logic [WORD_W-1:0] exp_word [BANKS];
    logic [LANE_W-1:0] exp_lane [BANKS];

    // Derivation 2: the cohort, recovered from `serve`.
    logic [BANKS-1:0]  coh_any;
    logic [WORD_W-1:0] coh_word [BANKS];
    logic [LANE_W-1:0] coh_lane [BANKS];

    logic       routing_ok;
    logic       leadership_ok;
    logic       serve_ok;
    logic       merge_complete;
    logic       one_word_per_bank;
    logic [SEL_W-1:0]  bad_bank;
    logic [LANE_W-1:0] bad_lane;
    logic       merge_seen;      // some bank retired more than one lane
    logic       deferral_seen;   // some residual lane was held back

    always_comb begin
        exp_sel   = '0;
        exp_serve = '0;
        for (int b = 0; b < BANKS; b++) begin
            exp_word[b] = '0;
            exp_lane[b] = '0;
        end
        // Lowest-index residual lane per bank, by a descending overwriting
        // sweep (see the header).
        for (int i = LANES - 1; i >= 0; i--) begin
            if (residual[i]) begin
                exp_sel[lane_b[i]]  = 1'b1;
                exp_word[lane_b[i]] = lane_w[i];
                exp_lane[lane_b[i]] = i[LANE_W-1:0];
            end
        end
        // Every residual lane reading its own bank's elected word retires:
        // the leader satisfies this trivially, its broadcast cohort by the
        // full-word compare. Merging on anything WEAKER than word equality --
        // the row field alone, say -- would retire a lane here that this
        // comparison leaves residual.
        for (int i = 0; i < LANES; i++) begin
            if (residual[i] && exp_sel[lane_b[i]]
                && (exp_word[lane_b[i]] == lane_w[i])) begin
                exp_serve[i] = 1'b1;
            end
        end

        // The cohort the unit actually retired, per bank: its lowest served
        // lane, and that lane's word. An ASCENDING sweep that writes only once
        // (the guard is coh_any), so what survives is the lowest.
        coh_any = '0;
        for (int b = 0; b < BANKS; b++) begin
            coh_word[b] = '0;
            coh_lane[b] = '0;
        end
        for (int i = 0; i < LANES; i++) begin
            if (serve[i] && !coh_any[lane_b[i]]) begin
                coh_any [lane_b[i]] = 1'b1;
                coh_word[lane_b[i]] = lane_w[i];
                coh_lane[lane_b[i]] = i[LANE_W-1:0];
            end
        end

        // ---- per-bank routing --------------------------------------------
        routing_ok     = 1'b1;
        leadership_ok  = 1'b1;
        bad_bank       = '0;
        merge_seen     = 1'b0;
        for (int b = 0; b < BANKS; b++) begin
            logic bank_ok;
            logic lead_ok;
            int   retired;
            retired = 0;
            for (int i = 0; i < LANES; i++) begin
                if (serve[i] && (int'(lane_b[i]) == b)) begin
                    retired = retired + 1;
                end
            end
            if (retired > 1) begin
                merge_seen = 1'b1;
            end
            if (bank_sel[b]) begin
                // The routing ports are pure wiring off the word the bank
                // RETIRED -- recovered from serve, so no elected word had to
                // cross the boundary for this to be checkable. bank_row is that
                // word's row field; bank_oob is that cohort's leader's own
                // lane_oob bit, which is the only reading under which the
                // consumer's per-bank suppression matches the lane it came
                // from.
                bank_ok = coh_any[b]
                          && (coh_word[b][SEL_W-1:0] == b[SEL_W-1:0])
                          && (out_row[b] == coh_word[b][SEL_W +: ROW_W])
                          && (bank_oob[b] == lane_oob[coh_lane[b]]);
                // ...and the lane that led it is the lowest RESIDUAL lane of
                // the bank, which is the election rule itself.
                lead_ok = (coh_lane[b] == exp_lane[b])
                          && (coh_word[b] == exp_word[b])
                          && residual[coh_lane[b]];
            end else begin
                // Valid only for banks set in bank_sel; every other bank's
                // slices read zero, and nothing retired against it.
                bank_ok = (out_row[b] == '0) && (bank_oob[b] == 1'b0)
                          && (retired == 0);
                lead_ok = 1'b1;
            end
            if (!(bank_ok && lead_ok) && routing_ok && leadership_ok) begin
                bad_bank = b[SEL_W-1:0];
            end
            routing_ok    = routing_ok    && bank_ok;
            leadership_ok = leadership_ok && lead_ok;
        end

        // ---- per-lane retirement -----------------------------------------
        serve_ok          = 1'b1;
        merge_complete    = 1'b1;
        one_word_per_bank = 1'b1;
        deferral_seen     = 1'b0;
        bad_lane          = '0;
        for (int i = 0; i < LANES; i++) begin
            if (serve[i]) begin
                // A retiring lane rides its bank's cohort word: this is what
                // keeps a selected bank down to ONE distinct word, and
                // therefore one row, per step.
                if (!(bank_sel[lane_b[i]] && coh_any[lane_b[i]]
                      && (coh_word[lane_b[i]] == lane_w[i]))) begin
                    one_word_per_bank = 1'b0;
                    if (serve_ok) bad_lane = i[LANE_W-1:0];
                end
            end else if (residual[i]) begin
                deferral_seen = 1'b1;
                // A deferred lane must be deferred for a reason: its bank is
                // claimed this step by a DIFFERENT word.
                if (!bank_sel[lane_b[i]] || !coh_any[lane_b[i]]
                    || (coh_word[lane_b[i]] == lane_w[i])) begin
                    merge_complete = 1'b0;
                    if (serve_ok) bad_lane = i[LANE_W-1:0];
                end
            end
            if (serve[i] != exp_serve[i]) begin
                if (serve_ok) bad_lane = i[LANE_W-1:0];
                serve_ok = 1'b0;
            end
        end

        // ---- obligations ---------------------------------------------------
        // Nothing outside the residual may retire (spec §2.6: an inactive lane
        // never enters the residual, so this is also what keeps a stale
        // address from being serviced).
        p_serve_subset: assert ((serve & ~residual) == '0)
            else $error("smem_conflict_drain: serve %h is not a subset of residual %h",
                        serve, residual);

        // Liveness: a non-empty residual always retires someone, so the
        // consumer's residual <= residual & ~serve loop terminates. Without
        // it, a broken election hangs the unit rather than answering wrongly.
        p_progress: assert (!(|residual) || (|serve))
            else $error("smem_conflict_drain: residual %h retired nobody",
                        residual);

        // A bank is selected exactly when some residual lane maps to it.
        p_bank_sel: assert (bank_sel == exp_sel)
            else $error("smem_conflict_drain: bank_sel %h != %h", bank_sel, exp_sel);

        // bank_row is the retired word's row field, bank_oob that word's
        // leader's range bit, and an unselected bank drives neither.
        p_routing: assert (routing_ok)
            else $error("smem_conflict_drain: bank %0d routing wrong (sel=%b row=%h oob=%b cohort word=%h lane=%0d)",
                        bad_bank, bank_sel[bad_bank], out_row[bad_bank],
                        bank_oob[bad_bank], coh_word[bad_bank],
                        coh_lane[bad_bank]);

        // Leader election is lowest-index: the lane the unit retired first on
        // a bank is the lowest residual lane mapping to it.
        p_leadership: assert (leadership_ok)
            else $error("smem_conflict_drain: bank %0d was led by lane %0d, not by its lowest residual lane %0d",
                        bad_bank, coh_lane[bad_bank], exp_lane[bad_bank]);

        // The served set is leaders plus their full-word broadcast cohort.
        p_serve_set: assert (serve_ok)
            else $error("smem_conflict_drain: lane %0d retirement %b != %b",
                        bad_lane, serve[bad_lane], exp_serve[bad_lane]);

        // One distinct word per selected bank...
        p_one_word_per_bank: assert (one_word_per_bank)
            else $error("smem_conflict_drain: lane %0d retired against a word its bank did not serve",
                        bad_lane);

        // ...and no residual lane left behind that its bank's elected word
        // would have carried.
        p_merge_complete: assert (merge_complete)
            else $error("smem_conflict_drain: lane %0d was deferred with no conflicting claim",
                        bad_lane);

        // ---- reachability ---------------------------------------------------
        c_broadcast_merge: cover (merge_seen);
        c_deferral: cover (deferral_seen);
        c_all_banks: cover (&bank_sel);
        c_single_bank_conflict: cover ($onehot(bank_sel) && deferral_seen);
        c_full_residual: cover (&residual);
        // The range verdict is routed at all, is routed off in the presence of
        // out-of-range lanes, and is routed per bank rather than per step.
        c_bank_oob_set: cover (|bank_oob);
        c_bank_oob_clear_with_oob_lane: cover ((|(lane_oob & residual))
                                               && (|bank_sel) && !(|bank_oob));
        c_bank_oob_mixed: cover ((|(bank_sel & bank_oob))
                                 && (|(bank_sel & ~bank_oob)));
    end

endmodule
