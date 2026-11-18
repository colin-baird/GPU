// fetch_unit — the §4.2 fetch stage: the per-warp next-fetch PC file, the round-robin pick,
// the static branch predictor, the redirect apply and the fetch→decode register's sideband.
// It is the sole writer of the warp PCs (§4.2).
//
// Spec: §4.1, §4.2, §4.3 (branch shadow), §6.2 (launch), §6.5 (retirement), §6.6 (reset).
// Sim mirror: `FetchStage` (sim/src/timing/fetch_stage.cpp) with
// `StaticDirectionalBranchPredictor` (sim/src/timing/branch_predictor.cpp).
//
// Ports:
//   lch_*         REGISTERED forward in: a launch sets each named warp's PC and residency.
//   deact_oh_q    REGISTERED forward in: ECALL retirement, one-hot or zero.
//   rdr_*         REGISTERED forward in: the branch redirect, registered once by
//                 frontend_cluster; rdz_clear out is rdr_oh_q.
//   busy_q, dq_oh_q, pend_oh_q, occ_q
//                 REGISTERED backward in: decode's and the buffer's committed state.
//   hd_pop        COMBINATIONAL backward in: the scheduler's pop.
//   fd_*_q        REGISTERED forward out: the fetch→decode sideband; fd_live is COMBINATIONAL.
//   im_*          instr_mem's read port; its rdata_q is the fetch→decode instruction word.
//   active_q, all_inactive, skip_*, arr_*   observability out.
//
// There is no writeback-stall input (§4.2: the front end is not frozen by the §4.7 stall) and
// no fault port: a wrong-path or past-the-end PC is speculation, and an illegal word on the
// committed path panics at issue (§4.8).
//
// Invariants:
//   1. elig_q[w] is exact: warp w is resident and its size + inflight < IB_DEPTH (§4.2).
//   2. sel_oh is one-hot or zero.
//   3. fd_oh_q is non-zero exactly while fd_valid_q is set.
//   4. arr_taken_raw_q equals the predictor map applied to arr_word_q.
//   5. A doomed word (fd_valid_q && !fd_live) is never enrolled by decode.
//   6. A word's arrival writes the PC file at most once.
//   7. active_q agrees with warp_scheduler's residency plane from a launch on, retirements aside.
//
// Design note: resources/rtl_units/fetch_unit.md
module fetch_unit #(
    parameter int unsigned NUM_WARPS  = issue_pkg::NUM_WARPS,
    parameter int unsigned WARP_W     = issue_pkg::WARP_W,
    // §4.2's per-warp buffer depth. Must equal the depth of the `instr_buffer` whose `occ_q`
    // arrives here: the threshold selects index it.
    parameter int unsigned IB_DEPTH   = 3,
    // §4.1's instruction-image size in RV32 words (default 8192 = 32 KB).
    parameter int unsigned IMEM_WORDS = 8192
) (
    input  logic clk,
    input  logic rst_n,

    // ---- kernel launch in (REGISTERED forward, §6.2 step 4) ---------------
    // A pulse sets every named warp's next-fetch address to `lch_pc` and its residency bit; a
    // warp launched on cycle N is first eligible on N+1. Argument preload (§6.3), STATUS.DONE
    // (§6.5) and CTRL.RESET (§6.6) belong to `soc_csr`.
    input  logic                               lch_valid,
    input  logic [31:0]                        lch_pc,
    input  logic [NUM_WARPS-1:0]               lch_warps,

    // ---- ECALL retirement in (REGISTERED forward, §6.5) -------------------
    // One-hot or zero. Clears the residency bit at this edge and opens the warp's doom window.
    input  logic [NUM_WARPS-1:0]               deact_oh_q,

    // ---- branch redirect in (REGISTERED forward, §4.2) --------------------
    // Applied in the cycle it stands: the warp's next-fetch address is set and its word in the
    // fetch register is doomed. Contract: `rdr_oh_q` is one-hot or zero and non-zero exactly
    // while `rdr_valid_q` stands.
    input  logic                               rdr_valid_q,
    input  logic [NUM_WARPS-1:0]               rdr_oh_q,
    input  logic [31:0]                        rdr_tgt_q,

    // ---- branch-shadow clear out (REGISTERED forward, §4.3) ---------------
    // §4.2 point 3 clears `branch_in_flight` as part of the fetch stage's redirect apply.
    output logic [NUM_WARPS-1:0]               rdz_clear,

    // ---- decode-side committed state in (REGISTERED backward, §4.2) -------
    // `busy_q`: decode's pending-slot valid. `dq_oh_q` / `pend_oh_q`: the warp in decode's rank
    // / pending slot, zero when empty; contract: one bit or none. `occ_q`: the buffer's valid
    // array, slot 0 = head, packed, so `occ_q[w][k-1]` is "warp w holds at least k entries".
    input  logic                               busy_q,
    input  logic [NUM_WARPS-1:0]               dq_oh_q,
    input  logic [NUM_WARPS-1:0]               pend_oh_q,
    input  logic [NUM_WARPS-1:0][IB_DEPTH-1:0] occ_q,

    // ---- scheduler pop in (COMBINATIONAL backward, §4.3) ------------------
    // Read per warp; correct for any subset. Contract: `hd_pop[w]` implies `occ_q[w][0]`.
    input  logic [NUM_WARPS-1:0]               hd_pop,

    // ---- fetch->decode register out (REGISTERED forward, §4.2) ------------
    // The sideband only; the word is `instr_mem`'s read register. `fd_oh_q` is zero exactly
    // when `fd_valid_q` is clear. `fd_live` (COMBINATIONAL) is the valid with every doom
    // masked; a consumer qualifies its take with it.
    output logic                               fd_valid_q,
    output logic [NUM_WARPS-1:0]               fd_oh_q,
    output logic [WARP_W-1:0]                  fd_warp_q,
    output logic [31:0]                        fd_pc_q,
    output logic                               fd_live,

    // ---- instruction memory port ------------------------------------------
    // `im_ren` is the only thing that moves `im_rdata_q`, so dropping it is the backpressure
    // hold. `im_raddr` is a word index (§4.1: instructions are 4-byte aligned).
    output logic                               im_ren,
    output logic [$clog2(IMEM_WORDS)-1:0]      im_raddr,
    input  logic [31:0]                        im_rdata_q,

    // ---- observability out -------------------------------------------------
    // `all_inactive` is the §6.5 residency fold, true the cycle after the last retirement
    // commits. The skip pulses are §4.2's `fetch_skip_backpressure` / `fetch_skip_all_full`,
    // mutually exclusive. `arr_taken` / `arr_next_pc` are the static prediction for the word
    // that stood in the fetch register last cycle, valid only if that word was live and new
    // (`arr_taken` is low otherwise).
    output logic [NUM_WARPS-1:0]               active_q,
    output logic                               all_inactive,
    output logic                               skip_backpressure,
    output logic                               skip_all_full,
    output logic                               arr_taken,
    output logic [31:0]                        arr_next_pc
);

    // ---- elaboration guards -----------------------------------------------
    // Static-assert idiom: instancing an undefined module fails elaboration under its name.
    // §4.2's head face is two deep for every warp, so the depth floor is two.
    localparam int BAD_DEPTH = (IB_DEPTH < 2) ? 1 : 0;
    generate
    if (BAD_DEPTH != 0) begin : g_depth_guard
        fetch_unit_ib_depth_must_be_at_least_two u_static_assert ();
    end
    endgenerate

    // The image must be addressable, and its word index must fit in a PC.
    localparam int BAD_WORDS = ((IMEM_WORDS < 2) || ($clog2(IMEM_WORDS) > 30))
                             ? 1 : 0;
    generate
    if (BAD_WORDS != 0) begin : g_words_guard
        fetch_unit_imem_words_out_of_range u_static_assert ();
    end
    endgenerate

    localparam int unsigned AW = $clog2(IMEM_WORDS);

    // Warps per precomputed pick partial: three (eligible, precedes) pairs per lookup.
    localparam int unsigned PGRP  = 3;
    localparam int unsigned PGRPS = (NUM_WARPS + PGRP - 1) / PGRP;

    localparam logic [WARP_W:0]   RR_ONE = 1;
    localparam logic [WARP_W:0]   NW_X   = (WARP_W+1)'(NUM_WARPS);
    localparam logic [WARP_W-1:0] NW_S   = WARP_W'(NUM_WARPS);

    genvar gw;
    genvar gg;
    genvar gi;

    // =========================================================================
    // Committed state
    // =========================================================================

    // The address each warp's next fetch uses; a plain flop feeding the address mux directly.
    logic [NUM_WARPS-1:0][31:0]           nxt_q;
    // Per-warp eligibility for this cycle, computed last cycle.
    logic [NUM_WARPS-1:0]                 elig_q;
    // The round-robin pointer.
    logic [WARP_W-1:0]                    rr_q;
    // pblk_q[w][g]: some warp of group g is eligible and precedes w in this cycle's scan.
    logic [NUM_WARPS-1:0][PGRPS-1:0]      pblk_q;
    // The two transients one cycle later: the second cycle of each doom window.
    logic [NUM_WARPS-1:0]                 rdr_oh_q2;
    logic [NUM_WARPS-1:0]                 deact_oh_q2;
    // The word that stood in the fetch register last cycle, and its PC.
    logic [31:0]                          arr_word_q;
    logic [31:0]                          arr_pc_q;
    // §4.2's direction verdict on that word, decoded from `im_rdata_q` a cycle early.
    logic                                 arr_taken_raw_q;
    logic [NUM_WARPS-1:0]                 arr_oh_q;
    logic                                 arr_valid_q;
    // The word standing in the fetch register is new this cycle (not held).
    logic                                 fd_new_q;
    // Squash marks. `spec_q`: last cycle's fetch was issued while its own warp's word stood in
    // the fetch register. `spec2_q`: it was issued while a taken arrival for its warp resolved.
    logic                                 spec_q;
    logic                                 spec2_q;

    // Declared ahead of the eligibility precompute, which reads them.
    logic [NUM_WARPS-1:0] sel_oh;
    logic                 hold;
    logic                 fetch_go;

    // =========================================================================
    // Arrival rank: raw capture
    // =========================================================================

    localparam logic [6:0] OPC_JAL    = 7'b1101111;
    localparam logic [6:0] OPC_BRANCH = 7'b1100011;

    // The word and sideband flops take `im_rdata_q` and the sideband through no logic.
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            arr_valid_q <= 1'b0;
            arr_oh_q    <= '0;
            fd_new_q    <= 1'b0;
        end else begin
            arr_valid_q <= fd_live && fd_new_q;
            arr_oh_q    <= fd_oh_q;
            fd_new_q    <= !hold;
        end
    end

    // The direction bit alone is decoded at the word's own edge: the squash, the hold, `fd_live`,
    // the read enable and the eligibility precompute all depend on it. It duplicates the map
    // applied to `arr_word_q` below; `p_taken_bit_matches_the_word`
    // (rtl/formal/fetch_unit_sva.sv) pins the two together.
    logic arr_taken_raw;

    assign arr_taken_raw =
        ((im_rdata_q[6:0] == OPC_BRANCH)
         && (im_rdata_q[14:12] != 3'h2) && (im_rdata_q[14:12] != 3'h3)
         && im_rdata_q[31])
        || (im_rdata_q[6:0] == OPC_JAL);

    // no-reset: arr_word_q / arr_pc_q / arr_taken_raw_q are consumed only
    // through terms qualified by arr_valid_q (reset) — the taken verdict, the
    // PC file's arrival write and the exported prediction alike.
    always_ff @(posedge clk) begin
        arr_word_q      <= im_rdata_q;
        arr_pc_q        <= fd_pc_q;
        arr_taken_raw_q <= arr_taken_raw;
    end

    // =========================================================================
    // Arrival rank: target and static prediction (§4.2)
    // =========================================================================
    // Bit-identical to `decode_unit`'s `dec_predicted_taken` and to
    // `StaticDirectionalBranchPredictor::predict()`, reserved-funct3 qualification included.

    logic [6:0] arr_opcode;

    assign arr_opcode = arr_word_q[6:0];

    // A taken word is a JAL or a backward branch; this picks which immediate the target uses.
    logic arr_is_jal;

    assign arr_is_jal = (arr_opcode == OPC_JAL);

    // The B- and J-format immediates (§2.1), byte-scaled.
    logic [31:0] arr_imm_b;
    logic [31:0] arr_imm_j;

    assign arr_imm_b = {{19{arr_word_q[31]}}, arr_word_q[31], arr_word_q[7],
                        arr_word_q[30:25], arr_word_q[11:8], 1'b0};
    assign arr_imm_j = {{11{arr_word_q[31]}}, arr_word_q[31], arr_word_q[19:12],
                        arr_word_q[20], arr_word_q[30:21], 1'b0};

    // §4.2's policy: a backward conditional branch (sign bit set) is taken, a forward one is
    // not; JAL is taken; JALR, SETRPC, JOIN and every other word fall through. BRANCH funct3
    // 0x2 / 0x3 is reserved (§2.1) and decodes to INVALID, so it predicts not taken.
    logic [31:0] arr_p4;
    logic [31:0] arr_pb;
    logic [31:0] arr_pj;
    logic [31:0] arr_tgt;

    // Qualified by a live new word having stood in the fetch register.
    assign arr_taken    = arr_valid_q && arr_taken_raw_q;

    // Three adders and one select behind them keep the opcode decode off the carry inputs.
    assign arr_p4 = arr_pc_q + 32'd4;
    assign arr_pb = arr_pc_q + arr_imm_b;
    assign arr_pj = arr_pc_q + arr_imm_j;

    assign arr_tgt     = arr_is_jal ? arr_pj : arr_pb;
    assign arr_next_pc = arr_taken  ? arr_tgt : arr_p4;

    // =========================================================================
    // Dooms, hold and read enable
    // =========================================================================

    logic [NUM_WARPS-1:0] kill_win_oh;
    logic                 doomed_rdr;
    logic                 doomed_spec;

    // Each transient's doom window is the cycle it stands and the next, which catches the fetch
    // the first cycle's pick may still have issued (design note, "The doom window").
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            rdr_oh_q2   <= '0;
            deact_oh_q2 <= '0;
        end else begin
            rdr_oh_q2   <= rdr_oh_q;
            deact_oh_q2 <= deact_oh_q;
        end
    end

    assign kill_win_oh = rdr_oh_q | rdr_oh_q2 | deact_oh_q | deact_oh_q2;

    assign doomed_rdr  = |(fd_oh_q & kill_win_oh);
    assign doomed_spec = (spec_q && arr_taken) || spec2_q;

    assign fd_live = fd_valid_q && !doomed_rdr && !doomed_spec;
    assign hold    = busy_q && fd_live;

    assign rdz_clear = rdr_oh_q;

    // Not `fetch_go`, for timing: a read accepted with nothing picked lands a word
    // `fd_valid_q` marks absent.
    assign im_ren = !hold;

    assign fetch_go          = !hold && (|sel_oh);
    assign skip_backpressure = hold;
    assign skip_all_full     = !hold && !(|sel_oh);

    // =========================================================================
    // Precompute rank: next cycle's eligibility (§4.2)
    // =========================================================================

    logic [NUM_WARPS-1:0] lch_oh;      // the launch pulse as a one-hot mask
    logic [NUM_WARPS-1:0] act_d;       // residency's next state
    logic [NUM_WARPS-1:0] blk_fetch;   // blocked, assuming w is picked this cycle
    logic [NUM_WARPS-1:0] blk_nofetch; // blocked, assuming it is not
    logic [NUM_WARPS-1:0] elig_d;

    assign lch_oh = {NUM_WARPS{lch_valid}} & lch_warps;

    // The highest index the threshold selects reach: `T >= IB_DEPTH + 2`, nothing in flight.
    localparam int unsigned SZ_HI = IB_DEPTH + 2;

    generate
    for (gw = 0; gw < NUM_WARPS; gw++) begin : g_elig
        // sz[j]: warp w's buffer holds at least j entries. Zero is always true, more than the
        // depth never.
        logic [SZ_HI:0] sz;

        for (gi = 0; gi <= int'(SZ_HI); gi++) begin : g_sz
            if (gi == 0) begin : g_zero
                assign sz[gi] = 1'b1;
            end else if (gi <= int'(IB_DEPTH)) begin : g_bit
                assign sz[gi] = occ_q[gw][gi-1];
            end else begin : g_over
                assign sz[gi] = 1'b0;
            end
        end

        // How many of the three in-flight slots (rank, pending slot, fetch register) hold w,
        // as a thermometer: `T >= m` is `size >= m − n`.
        logic n1;
        logic n2;
        logic n3;
        assign n1 = dq_oh_q[gw] || pend_oh_q[gw] || fd_oh_q[gw];
        assign n2 = (dq_oh_q[gw] && pend_oh_q[gw])
                 || (dq_oh_q[gw] && fd_oh_q[gw])
                 || (pend_oh_q[gw] && fd_oh_q[gw]);
        assign n3 = dq_oh_q[gw] && pend_oh_q[gw] && fd_oh_q[gw];

        // tge[i] = (T >= IB_DEPTH - 1 + i), T = size + in-flight; a negative index clamps to
        // the tautology `size >= 0`.
        logic [3:0] tge;

        for (gi = 0; gi < 4; gi++) begin : g_tge
            localparam int TH  = int'(IB_DEPTH) - 1 + gi;
            localparam int I1  = (TH - 1 < 0) ? 0 : TH - 1;
            localparam int I2  = (TH - 2 < 0) ? 0 : TH - 2;
            localparam int I3  = (TH - 3 < 0) ? 0 : TH - 3;
            assign tge[gi] = n3 ? sz[I3]
                           : n2 ? sz[I2]
                           : n1 ? sz[I1]
                                : sz[TH];
        end

        // The two ways an instruction leaves the front end at this edge: popped, or the fetch
        // register's word discarded under any doom.
        logic pop;
        logic dead;
        assign pop  = hd_pop[gw];
        assign dead = fd_oh_q[gw] && (kill_win_oh[gw] || doomed_spec);

        // A launch beats a same-warp retirement. This is `active_q`'s next state.
        assign act_d[gw] = (active_q[gw] && !deact_oh_q[gw]) || lch_oh[gw];

        // Blocked when T >= IB_DEPTH + pop + dead without a fetch of w, or
        // T >= IB_DEPTH - 1 + pop + dead with one (design note, "The maintained quantity").
        assign blk_nofetch[gw] = (pop && dead) ? tge[3]
                               : (pop || dead) ? tge[2]
                                               : tge[1];
        assign blk_fetch[gw]   = (pop && dead) ? tge[2]
                               : (pop || dead) ? tge[1]
                                               : tge[0];

        // A redirected warp's buffer and decode slots are empty at this edge, so it holds at
        // most the dead word this cycle may fetch and is never blocked next cycle.
        assign elig_d[gw] = act_d[gw]
                         && (rdr_oh_q[gw]
                             || !((!hold && sel_oh[gw]) ? blk_fetch[gw]
                                                        : blk_nofetch[gw]));
    end
    endgenerate

    // Reset all-ineligible, pairing with residency's all-inactive reset (§6.6).
    always_ff @(posedge clk) begin
        if (!rst_n) elig_q <= '0;
        else        elig_q <= elig_d;
    end

    // =========================================================================
    // Pick rank: the round-robin scan (§4.2)
    // =========================================================================

    // Eligible, and no eligible warp precedes w in scan order.
    generate
    for (gw = 0; gw < NUM_WARPS; gw++) begin : g_pick
        assign sel_oh[gw] = elig_q[gw] && !(|pblk_q[gw]);
    end
    endgenerate

    // Binary winner index for the sideband only. `sel_oh` is one-hot or zero, so this is an
    // encode, not a priority select.
    logic [WARP_W-1:0] sel_warp;
    always_comb begin
        sel_warp = '0;
        for (int unsigned w = 0; w < NUM_WARPS; w++) begin
            if (sel_oh[w]) sel_warp = WARP_W'(w);
        end
    end

    // =========================================================================
    // Fetch address
    // =========================================================================

    // Two-level AND-OR over plain `nxt_q` flops: three (select, candidate) pairs per group
    // partial, then an OR of the partials. The partials are kept because, left alone,
    // synthesis emits the OR as a chain; timing-driven, and undoing it needs a fit.
    localparam int unsigned MUX_GRP  = 3;
    localparam int unsigned MUX_NGRP = (NUM_WARPS + MUX_GRP - 1) / MUX_GRP;

    (* keep = 1, dont_touch = "yes" *) logic [MUX_NGRP-1:0][31:0] addr_part;

    generate
    for (gg = 0; gg < MUX_NGRP; gg++) begin : g_addr_part
        localparam int unsigned W_LO = gg * MUX_GRP;
        localparam int unsigned W_HI = ((gg + 1) * MUX_GRP < NUM_WARPS)
                                     ? (gg + 1) * MUX_GRP : NUM_WARPS;
        always_comb begin
            addr_part[gg] = '0;
            for (int unsigned w = W_LO; w < W_HI; w++) begin
                addr_part[gg] = addr_part[gg] | ({32{sel_oh[w]}} & nxt_q[w]);
            end
        end
    end
    endgenerate

    logic [31:0] addr_sel;
    always_comb begin
        addr_sel = '0;
        for (int unsigned g = 0; g < MUX_NGRP; g++) begin
            addr_sel = addr_sel | addr_part[g];
        end
    end

    assign im_raddr = addr_sel[AW+1:2];

    assign all_inactive = ~|active_q;

    // =========================================================================
    // Fetch->decode register sideband (§4.2)
    // =========================================================================

    // Under `!hold`, `fetch_go` is `|sel_oh`, so `fd_oh_q` is non-zero exactly while
    // `fd_valid_q` is set.
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            fd_valid_q <= 1'b0;
            fd_oh_q    <= '0;
        end else if (!hold) begin
            fd_valid_q <= fetch_go;
            fd_oh_q    <= sel_oh;
        end
    end

    // no-reset: fd_warp_q / fd_pc_q are consumed only while fd_valid_q (reset)
    // is set. `fetch_go` is low on a hold, so a held word keeps its sideband.
    always_ff @(posedge clk) begin
        if (fetch_go) begin
            fd_warp_q <= sel_warp;
            fd_pc_q   <= addr_sel;
        end
    end

    // =========================================================================
    // Squash marks
    // =========================================================================

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            spec_q  <= 1'b0;
            spec2_q <= 1'b0;
        end else begin
            spec_q  <= fetch_go && (|(sel_oh & fd_oh_q));
            spec2_q <= fetch_go && arr_taken && (|(sel_oh & arr_oh_q));
        end
    end

    // =========================================================================
    // PC file (§4.2, §6.2) and warp residency (§6.2, §6.5, §6.6)
    // =========================================================================

    generate
    for (gw = 0; gw < NUM_WARPS; gw++) begin : g_warp_state
        logic        rdr_hit;
        logic        arr_hit;
        logic        seq_hit;
        logic        early_any;
        logic [31:0] early_val;
        logic [31:0] nxt_d;

        assign rdr_hit = rdr_valid_q && rdr_oh_q[gw];
        assign arr_hit = arr_taken && arr_oh_q[gw];

        // `sel_oh[gw]` already implies `|sel_oh`, so `fetch_go`'s reduction is left out.
        assign seq_hit = sel_oh[gw] && !hold;

        // Priority: launch > redirect > taken arrival > sequential +4 > retain. The three
        // early arms resolve beside the pick into `early_val` (retain as its default), and the
        // pick then chooses between that and the increment. The flop has no clock enable.
        assign early_any = lch_oh[gw] || rdr_hit || arr_hit;
        assign early_val = lch_oh[gw] ? lch_pc
                         : rdr_hit    ? rdr_tgt_q
                         : arr_hit    ? arr_tgt
                                      : nxt_q[gw];

        assign nxt_d = (seq_hit && !early_any) ? (nxt_q[gw] + 32'd4)
                                               : early_val;

        always_ff @(posedge clk) begin
            if (!rst_n) nxt_q[gw] <= 32'd0;
            else        nxt_q[gw] <= nxt_d;
        end
    end
    endgenerate

    // Takes the same next state the eligibility precompute reads. Reset all-inactive (§6.6).
    always_ff @(posedge clk) begin
        if (!rst_n) active_q <= '0;
        else        active_q <= act_d;
    end

    // =========================================================================
    // Round-robin pointer and scan order (§4.2)
    // =========================================================================
    // The pointer advances every cycle, hold and skip included (§4.2); wrap-safe for a
    // non-power-of-two NUM_WARPS. prio_d[w][v]: v precedes w in next cycle's scan order.
    logic [WARP_W:0]                     rr_sum;
    logic [WARP_W-1:0]                   rr_wrap;
    logic [WARP_W-1:0]                   rr_d;
    logic [NUM_WARPS-1:0][WARP_W:0]      pos_d;
    logic [NUM_WARPS-1:0][NUM_WARPS-1:0] prio_d;

    assign rr_sum  = {1'b0, rr_q} + RR_ONE;
    assign rr_wrap = rr_sum[WARP_W-1:0] - NW_S;
    assign rr_d    = (rr_sum >= NW_X) ? rr_wrap : rr_sum[WARP_W-1:0];

    // Each warp's scan position next cycle, (w - rr_d) mod NUM_WARPS, one bit wider than an index.
    always_comb begin
        for (int unsigned x = 0; x < NUM_WARPS; x++) begin
            logic [WARP_W:0] xw;
            xw = (WARP_W+1)'(x);
            pos_d[x] = (xw >= {1'b0, rr_d}) ? (xw - {1'b0, rr_d})
                                            : ((xw + NW_X) - {1'b0, rr_d});
        end
    end

    always_comb begin
        for (int unsigned w = 0; w < NUM_WARPS; w++) begin
            for (int unsigned v = 0; v < NUM_WARPS; v++) begin
                prio_d[w][v] = (pos_d[v] < pos_d[w]);
            end
        end
    end

    always_ff @(posedge clk) begin
        if (!rst_n) rr_q <= '0;
        else        rr_q <= rr_d;
    end

    // =========================================================================
    // Pick partials, one cycle ahead (§4.2)
    // =========================================================================
    // pblk_d[w][g]: some warp of group g is eligible next cycle and precedes w in next cycle's
    // scan. `prio_d[w][w]` is false, so w's own group needs no exclusion.
    logic [NUM_WARPS-1:0][PGRPS-1:0] pblk_d;

    generate
    for (gw = 0; gw < NUM_WARPS; gw++) begin : g_pblk
        for (gg = 0; gg < int'(PGRPS); gg++) begin : g_grp
            localparam int unsigned V_LO = gg * PGRP;
            localparam int unsigned V_HI = ((gg + 1) * PGRP < NUM_WARPS)
                                         ? (gg + 1) * PGRP : NUM_WARPS;
            always_comb begin
                pblk_d[gw][gg] = 1'b0;
                for (int unsigned v = V_LO; v < V_HI; v++) begin
                    pblk_d[gw][gg] = pblk_d[gw][gg]
                                   | (elig_d[v] && prio_d[gw][v]);
                end
            end
        end
    end
    endgenerate

    always_ff @(posedge clk) begin
        if (!rst_n) pblk_q <= '0;
        else        pblk_q <= pblk_d;
    end

endmodule
