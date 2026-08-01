// smem_conflict_drain_sva — bound-in checker for smem_conflict_drain
// (rtl/formal: never synthesized; attached by smem_conflict_drain_bind.sv,
// which is added only to the Verilated TB sources).
//
// NO CLOCK, BY CONSTRUCTION. The unit is a pure combinational function of
// (residual, lane_word) — the consumer owns the register that makes it a
// drain. There is therefore no clock in scope to bind to and no `posedge` for
// a concurrent property to sample on, so every obligation below is an
// IMMEDIATE assertion evaluated with the function's own settling. That is the
// right shape for the claim as well as the only available one: what the unit
// owes is a property of each evaluation in isolation, not of a sequence.
//
// p_* are the unit's obligations; c_* are reachability covers that say the
// stimulus actually reached the merge, the deferral and the bank-parallel
// corners rather than idling past them. There are no a_* assumptions: the cell
// constrains its driver in no way at all, and an ALL-ZERO residual is a legal
// input — the consumer presents one on every idle cycle — for which every
// output must read zero. Assuming a non-empty residual here would be an
// over-constraint that the consumer's own TB would then trip over.
//
// THE ELECTION IS RE-DERIVED, NOT TRANSCRIBED. The expected leader per bank is
// computed by a DESCENDING sweep whose writes overwrite, so the surviving
// entry is the lowest-indexed residual lane — the structural opposite of the
// unit's ascending first-write-wins form. A shared off-by-one in the sweep
// direction is what that buys: the two derivations agree only if the rule
// itself (spec §5.7: "Each bank takes the LOWEST-INDEXED residual lane that
// maps to it") is what both implement.
//
// The per-bank and per-lane obligations are folded into flags and asserted
// once, with the offending index captured, rather than asserted inside the
// loops: an immediate assertion in an unrolled loop has no distinct name to
// report under.
module smem_conflict_drain_sva (
    input logic [smem_pkg::LANES-1:0]                        residual,
    input logic [smem_pkg::LANES*smem_pkg::WORD_IDX_W-1:0]   lane_word,
    input logic [smem_pkg::LANES-1:0]                        serve,
    input logic [smem_pkg::BANKS-1:0]                        bank_sel,
    input logic [smem_pkg::BANKS*smem_pkg::WORD_IDX_W-1:0]   bank_word,
    input logic [smem_pkg::BANKS*smem_pkg::BANK_ROW_W-1:0]   bank_row,
    input logic [smem_pkg::BANKS*smem_pkg::LANE_W-1:0]       bank_lane
);

    localparam int LANES  = smem_pkg::LANES;
    localparam int BANKS  = smem_pkg::BANKS;
    localparam int WORD_W = smem_pkg::WORD_IDX_W;
    localparam int SEL_W  = smem_pkg::BANK_SEL_W;
    localparam int ROW_W  = smem_pkg::BANK_ROW_W;
    localparam int LANE_W = smem_pkg::LANE_W;

    logic [WORD_W-1:0] lane_w [LANES];
    logic [SEL_W-1:0]  lane_b [LANES];
    logic [WORD_W-1:0] out_word [BANKS];
    logic [ROW_W-1:0]  out_row  [BANKS];
    logic [LANE_W-1:0] out_lane [BANKS];

    genvar gl;
    genvar gb;
    generate
    for (gl = 0; gl < LANES; gl++) begin : g_lane
        assign lane_w[gl] = lane_word[gl*WORD_W +: WORD_W];
        assign lane_b[gl] = lane_w[gl][SEL_W-1:0];
    end
    for (gb = 0; gb < BANKS; gb++) begin : g_bank
        assign out_word[gb] = bank_word[gb*WORD_W +: WORD_W];
        assign out_row [gb] = bank_row [gb*ROW_W  +: ROW_W ];
        assign out_lane[gb] = bank_lane[gb*LANE_W +: LANE_W];
    end
    endgenerate

    logic [BANKS-1:0]  exp_sel;
    logic [LANES-1:0]  exp_serve;
    logic [WORD_W-1:0] exp_word [BANKS];
    logic [LANE_W-1:0] exp_lane [BANKS];

    logic       routing_ok;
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
        // full-word compare.
        for (int i = 0; i < LANES; i++) begin
            if (residual[i] && exp_sel[lane_b[i]]
                && (exp_word[lane_b[i]] == lane_w[i])) begin
                exp_serve[i] = 1'b1;
            end
        end

        // ---- per-bank routing --------------------------------------------
        routing_ok = 1'b1;
        bad_bank   = '0;
        merge_seen = 1'b0;
        for (int b = 0; b < BANKS; b++) begin
            logic bank_ok;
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
                // The elected word's own bank field must BE this bank; the
                // row port must be that word's row field; the lane port must
                // be the electing lane, and it must be a residual lane
                // actually holding the elected word.
                bank_ok = (out_word[b][SEL_W-1:0] == b[SEL_W-1:0])
                          && (out_row[b] == out_word[b][SEL_W +: ROW_W])
                          && (out_lane[b] == exp_lane[b])
                          && (out_word[b] == exp_word[b])
                          && residual[out_lane[b]]
                          && (lane_w[out_lane[b]] == out_word[b]);
            end else begin
                // Valid only for banks set in bank_sel; every other bank's
                // slices read zero.
                bank_ok = (out_word[b] == '0) && (out_row[b] == '0)
                          && (out_lane[b] == '0) && (retired == 0);
            end
            if (!bank_ok && routing_ok) begin
                bad_bank = b[SEL_W-1:0];
            end
            routing_ok = routing_ok && bank_ok;
        end

        // ---- per-lane retirement -----------------------------------------
        serve_ok          = 1'b1;
        merge_complete    = 1'b1;
        one_word_per_bank = 1'b1;
        deferral_seen     = 1'b0;
        bad_lane          = '0;
        for (int i = 0; i < LANES; i++) begin
            if (serve[i]) begin
                // A retiring lane rides its own bank's elected word: this is
                // what keeps a selected bank down to ONE distinct word, and
                // therefore one row, per step.
                if (!(bank_sel[lane_b[i]] && (out_word[lane_b[i]] == lane_w[i]))) begin
                    one_word_per_bank = 1'b0;
                    if (serve_ok) bad_lane = i[LANE_W-1:0];
                end
            end else if (residual[i]) begin
                deferral_seen = 1'b1;
                // A deferred lane must be deferred for a reason: its bank is
                // claimed this step by a DIFFERENT word.
                if (!bank_sel[lane_b[i]] || (out_word[lane_b[i]] == lane_w[i])) begin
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

        // Leader election is lowest-index, and the routing ports are pure
        // wiring off the elected word.
        p_routing: assert (routing_ok)
            else $error("smem_conflict_drain: bank %0d routing wrong (sel=%b word=%h row=%h lane=%0d)",
                        bad_bank, bank_sel[bad_bank], out_word[bad_bank],
                        out_row[bad_bank], out_lane[bad_bank]);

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
    end

endmodule
