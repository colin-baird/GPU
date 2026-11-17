// reconv_stack — the per-warp active mask, armed rpc and parked-group stack of spec §2.6,
// owned here as architectural state the way the register file owns the GPRs.
//
// Spec: §2.6 (divergence, the JOIN drain loop, panics 0x5/0x6), §4.2 (redirect),
// §4.3 (branch shadow), §4.7 (freeze), §4.8.1 (panic).
// Sim mirror: no timing-model stage. The golden model is the functional model's state
// (`FunctionalModel::active_mask_`, `armed_rpc_`, `div_stack_`); the walk and redirect
// slot correspond to `ALUUnit`'s `walk_left_` / `walk_switch_` / `slot_valid_`.
//
// Ports:
//   lch_*        in, REGISTERED forward (§6.2): resets each named warp's state.
//   ar_*         in, REGISTERED forward: the scheduler's ACT rank, one pulse per issued op.
//   dp_*         in, REGISTERED forward: the ALU's dispatch face, shadowed to find EX3.
//   wb_stall_q, was_frozen_q  in, REGISTERED backward from `wb_arbiter` (§4.7).
//   dv_push_*    in from `alu_unit`, COMBINATIONAL during EX3.
//   jn_*         out to `alu_unit`, COMBINATIONAL during EX3, off the s2 verdict flops.
//   rdr_busy     in, COMBINATIONAL: `alu_unit` drives its own redirect this cycle.
//   mask_q       out, REGISTERED forward to the scheduler (§4.3, §8).
//   rc_hold, rc_clear  out, COMBINATIONAL backward: shadow-clear veto and late clear.
//   rdr_*        out, REGISTERED forward (§4.2): a walk's redirect, from a per-warp slot.
//   pn_*         out, COMBINATIONAL during EX3: the 0x5/0x6 panic face.
//
// Parameters: DEPTH is a power of two with 4 <= DEPTH <= 1 << dispatch_pkg::JOIN_N_W.
//
// Invariants:
//   1. A push and a JOIN resolve never share a cycle (the ALU resolves one op per cycle).
//   2. run_q is the length of the spent run at the top that shares the top's rpc.
//   3. run_below and below_take, written at push, stay exact while the entry is stacked.
//   4. A warp's stack is quiescent from its JOIN's s1 rank to its resolve.
//   5. The refill read address never equals a write address while wen is high.
//   6. rdr_valid is never high with rdr_busy, and never for two warps at once.
//   7. rc_hold stands every cycle a warp owes drain work; rc_clear ends each hold.
//   8. A conditional branch's own EX3 clears the arm; every other non-SETRPC clears it
//      at issue.
//   9. A push that panics changes no state.
//
// Design note: resources/rtl_units/reconv_stack.md
module reconv_stack #(
    parameter int unsigned NUM_WARPS = dispatch_pkg::NUM_WARPS,

    // The §2.6 `divergence_stack_depth`: a power of two (prim_ram_mlab) and >= 4
    // (the parked refill address). 32 is the SimConfig default.
    parameter int unsigned DEPTH = 32
) (
    input  logic clk,
    input  logic rst_n,

    // ---- kernel launch in (REGISTERED forward, §6.2 step 4) ---------------
    // Resets each named warp's mask to all-ones (§2.6), its arm and its stack.
    input  logic                                   lch_valid,
    input  logic [NUM_WARPS-1:0]                   lch_warps,

    // ---- issue-stage arm face in (REGISTERED forward, §2.6) ---------------
    // One pulse per issued instruction. `ar_setrpc` arms with `ar_pc + ar_imm`;
    // anything else clears, except `ar_hold` (a conditional branch). The address
    // arrives as two addends, already flopped in the scheduler's ACT-rank bundle,
    // so the add sits here between registers rather than on the scheduler's path.
    input  logic                                   ar_valid,
    input  logic [dispatch_pkg::WARP_W-1:0]        ar_warp,
    input  logic                                   ar_setrpc,
    input  logic                                   ar_hold,
    input  logic [31:0]                            ar_pc,
    input  logic [31:0]                            ar_imm,

    // ---- dispatch snoop in (REGISTERED forward, §4.4/§4.5) ----------------
    // `alu_unit`'s own input face, shadowed here through three ranks with the
    // ALU's advance rule, so this unit knows which cycle is a JOIN's EX3.
    input  logic                                   dp_valid_q,
    input  dispatch_pkg::dispatch_bundle_t         dp_bundle_q,

    // ---- the writeback freeze in (REGISTERED backward, §4.7) --------------
    // `wb_stall_q` high: this edge is frozen; the shadow pipe and the walk hold.
    // `was_frozen_q`: the previous edge was frozen; the once-per-op key shared
    // with `alu_unit`'s `side_fire`.
    input  logic                                   wb_stall_q,
    input  logic                                   was_frozen_q,

    // ---- ALU divergence push in (COMBINATIONAL, the EX3 cycle, §2.6) ------
    // `alu_unit`'s `dv_push_*`, pin for pin. The armed rpc is this unit's own.
    input  logic                                   dv_push,
    input  logic [dispatch_pkg::WARP_W-1:0]        dv_push_warp,
    input  logic [31:0]                            dv_push_other_pc,
    input  logic [dispatch_pkg::LANES-1:0]         dv_push_other_mask,
    input  logic [dispatch_pkg::LANES-1:0]         dv_push_restore_mask,

    // ---- JOIN answer out (COMBINATIONAL, the EX3 cycle, §2.6) -------------
    // Read off the s2 verdict flops. `jn_valid` stands through a frozen
    // re-presentation; the other fields are then stale, and every reader sits
    // behind `!was_frozen_q`.
    output logic                                   jn_valid,
    output dispatch_pkg::alu_join_e                jn_outcome,
    output logic [31:0]                            jn_next_pc,
    output logic [dispatch_pkg::JOIN_N_W-1:0]      jn_drain_n,

    // ---- redirect-channel claim in (COMBINATIONAL, the EX3 cycle, §4.2) ---
    // High exactly when `alu_unit` drives its own `rdr_*`; a pending slot holds
    // while it stands. It reaches only the slots' present and clear.
    input  logic                                   rdr_busy,

    // ---- per-warp active mask out (REGISTERED forward, §4.3) -------------
    output logic [NUM_WARPS-1:0][dispatch_pkg::LANES-1:0] mask_q,

    // ---- shadow-clear control out (COMBINATIONAL backward, §4.3) ----------
    // `rc_hold`: this warp owes drain work beyond this cycle, so its shadow must not
    // clear. `rc_clear`: the late clear on the cycle the drain finishes. The
    // scheduler applies `((bs_clear | rdz_clear) & ~rc_hold) | rc_clear`; a veto
    // alone would swallow the ALU's only clear on its drain-busy fallback.
    output logic [NUM_WARPS-1:0]                   rc_hold,
    output logic [NUM_WARPS-1:0]                   rc_clear,

    // ---- deep-drain redirect out (REGISTERED forward, §4.2) ---------------
    // From the per-warp slot that a >= 2-entry walk's switch-ending final pop loads;
    // a flop bank qualified by `!rdr_busy`. Never high with `rdr_busy` and never for
    // two warps, so the composition ORs it with `alu_unit`'s face.
    output logic                                   rdr_valid,
    output logic [dispatch_pkg::WARP_W-1:0]        rdr_warp,
    output logic [31:0]                            rdr_target,

    // ---- panic face out (§4.8.1): causes 0x5 and 0x6 ----------------------
    output logic                                   pn_valid,
    output logic [dispatch_pkg::WARP_W-1:0]        pn_warp,
    output logic [31:0]                            pn_pc,
    output logic [3:0]                             pn_cause
);

    // Geometry aliases (no import — the frontend-intersection subset,
    // rtl_coding_standard.md § Imports).
    localparam int LANES    = dispatch_pkg::LANES;
    localparam int WARP_W   = dispatch_pkg::WARP_W;
    localparam int JOIN_N_W = dispatch_pkg::JOIN_N_W;

    // Stack-pointer width holds 0..DEPTH inclusive; the run counter holds the
    // same range (a run cannot exceed the stack).
    localparam int SP_W  = $clog2(DEPTH + 1);
    localparam int RUN_W = SP_W;
    localparam int AD_W  = $clog2(DEPTH);

    // §2.6 panic causes.
    localparam logic [3:0] CAUSE_OVERFLOW = 4'h5;
    localparam logic [3:0] CAUSE_NO_RPC   = 4'h6;

    // The parked-group entry (§2.6) plus the push-time fields `run_below` and
    // `below_take`.
    typedef struct packed {
        logic [31:0]        rpc;
        logic [31:0]        other_pc;
        logic [LANES-1:0]   other_mask;
        logic [LANES-1:0]   restore_mask;
        logic [RUN_W-1:0]   run_below;
        logic               below_take;
    } entry_t;

    localparam int ENTRY_W = 32 + 32 + LANES + LANES + RUN_W + 1;   // 135 at DEPTH 32

    localparam logic [RUN_W-1:0] RUN_ONE  = {{(RUN_W-1){1'b0}}, 1'b1};
    localparam logic [RUN_W-1:0] RUN_TWO  = {{(RUN_W-2){1'b0}}, 2'b10};
    localparam logic [SP_W-1:0]  SP_ONE   = {{(SP_W-1){1'b0}}, 1'b1};
    localparam logic [SP_W-1:0]  SP_TWO   = {{(SP_W-2){1'b0}}, 2'b10};
    localparam logic [SP_W-1:0]  SP_THREE = {{(SP_W-2){1'b0}}, 2'b11};
    localparam logic [SP_W-1:0]  SP_MAX   = SP_W'(DEPTH);
    // The parked refill address (design note, invariant 6).
    localparam logic [AD_W-1:0]  AD_PARK  = {AD_W{1'b1}};

    // =========================================================================
    // The ALU shadow pipe: s0/s1/s2 mirror alu_unit's e0/e1/e2; s2 stands at EX3
    // =========================================================================
    // Same advance rule as the ALU ranks; carries only the warp, the PC (a JOIN's
    // address is its PC, §2.6) and the two class bits.
    logic exec_alu;
    logic sn_join;
    logic sn_branch;

    assign exec_alu  = dp_valid_q && (dp_bundle_q.unit == dispatch_pkg::UNIT_ALU);
    assign sn_join   = (dp_bundle_q.op[9:8] == dispatch_pkg::ALU_CLS_SPECIAL)
                    && (dp_bundle_q.op[6:4] == dispatch_pkg::ALU_SP_JOIN);
    assign sn_branch = (dp_bundle_q.op[9:8] == dispatch_pkg::ALU_CLS_BRANCH);

    logic              s0_valid_q, s1_valid_q, s2_valid_q;
    logic [WARP_W-1:0] s0_warp_q,  s1_warp_q,  s2_warp_q;
    logic [31:0]       s0_pc_q,    s1_pc_q,    s2_pc_q;
    logic              s0_join_q,  s1_join_q,  s2_join_q;
    logic              s0_br_q,    s1_br_q,    s2_br_q;

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            s0_valid_q <= 1'b0;
            s1_valid_q <= 1'b0;
            s2_valid_q <= 1'b0;
        end else if (!wb_stall_q) begin
            s0_valid_q <= exec_alu;
            s1_valid_q <= s0_valid_q;
            s2_valid_q <= s1_valid_q;
        end
    end

    // no-reset: each rank's payload is only consumed when its valid (reset) is
    // set — `alu_unit`'s own idiom for the same ranks.
    always_ff @(posedge clk) begin
        if (exec_alu && !wb_stall_q) begin
            s0_warp_q <= dp_bundle_q.warp;
            s0_pc_q   <= dp_bundle_q.pc;
            s0_join_q <= sn_join;
            s0_br_q   <= sn_branch;
        end
        if (s0_valid_q && !wb_stall_q) begin
            s1_warp_q <= s0_warp_q;
            s1_pc_q   <= s0_pc_q;
            s1_join_q <= s0_join_q;
            s1_br_q   <= s0_br_q;
        end
        if (s1_valid_q && !wb_stall_q) begin
            s2_warp_q <= s1_warp_q;
            s2_pc_q   <= s1_pc_q;
            s2_join_q <= s1_join_q;
            s2_br_q   <= s1_br_q;
        end
    end

    // The resolve cycle: the answer stands through a frozen re-presentation; the
    // state change fires once, on the same `was_frozen_q` key as `alu_unit`.
    logic jn_res;
    logic jn_fire;
    logic br_fire;

    assign jn_res  = s2_valid_q && s2_join_q;
    assign jn_fire = jn_res && !was_frozen_q;
    assign br_fire = s2_valid_q && s2_br_q && !was_frozen_q;

    // =========================================================================
    // Per-warp state
    // =========================================================================
    logic [NUM_WARPS-1:0][LANES-1:0] mask_d;
    logic [NUM_WARPS-1:0]            arm_valid_q;
    logic [NUM_WARPS-1:0][31:0]      arm_addr_q;
    logic [NUM_WARPS-1:0][SP_W-1:0]  sp_q;
    logic [NUM_WARPS-1:0][RUN_W-1:0] run_q;
    // The two-deep cache is stored flat and read through `entry_t` casts per warp:
    // member access on an array element is outside the multi-frontend subset (the
    // yosys frontend invents a wire for it).
    logic [NUM_WARPS-1:0][ENTRY_W-1:0] top_q;
    logic [NUM_WARPS-1:0][ENTRY_W-1:0] nxt_q;
    // `top.other_mask != 0`, kept as a flag written at every `top_q` write so the
    // verdict reads one flop instead of a 32-bit zero-test.
    logic [NUM_WARPS-1:0]              toplive_q;

    // The walk, per warp. `wk_left_q` counts the pops owed after the resolve
    // cycle's own first pop. Every entry it pops is spent and tagged with the
    // JOIN's address, and its final pop's switch test is the top's `below_take`.
    logic [NUM_WARPS-1:0]            wk_active_q;
    logic [NUM_WARPS-1:0][RUN_W-1:0] wk_left_q;

    // The redirect slots: a switch-ending final pop's owed redirect, per warp.
    logic [NUM_WARPS-1:0]            rs_valid_q;
    logic [NUM_WARPS-1:0][31:0]      rs_pc_q;

    // =========================================================================
    // Per-warp precompute: what each warp answers about its own top
    // =========================================================================
    // Each slice reads only its own warp's flops (and, for `w_p_eq`, the s1 address).
    logic [NUM_WARPS-1:0] w_p_eq;      // top.rpc == the s1 rank's JOIN address
    logic [NUM_WARPS-1:0] w_top_bt;    // top.below_take
    logic [NUM_WARPS-1:0][ENTRY_W-1:0] w_pushent;
    logic [NUM_WARPS-1:0][ENTRY_W-1:0] w_nxtref;    // stack RAM refill data
    // The top with its parked group SPENT (`other_mask` cleared) — the one
    // mutation §2.6 makes to an entry that stays on the stack.
    logic [NUM_WARPS-1:0][ENTRY_W-1:0] w_topspent;
    // Fields the non-per-warp blocks below read. Exported as plain vectors
    // for the same subset reason as the storage itself.
    logic [NUM_WARPS-1:0][LANES-1:0]   w_top_other;
    logic [NUM_WARPS-1:0][LANES-1:0]   w_top_restore;
    logic [NUM_WARPS-1:0][RUN_W-1:0]   w_top_runbelow;
    logic [NUM_WARPS-1:0][LANES-1:0]   w_nxt_other;
    logic [NUM_WARPS-1:0][31:0]        w_nxt_otherpc;
    logic [NUM_WARPS-1:0][31:0]        w_nextpc;      // the switch target, per warp

    // genvar declared outside the loop header, inside an explicit generate
    // region (rtl_coding_standard.md § The subset is pinned empirically).
    genvar gw;

    generate
    for (gw = 0; gw < NUM_WARPS; gw++) begin : g_warp_pre
        // The cache pair, unpacked once for this slice.
        entry_t top_l;
        entry_t nxt_l;
        assign top_l = entry_t'(top_q[gw]);
        assign nxt_l = entry_t'(nxt_q[gw]);

        assign w_top_other[gw]    = top_l.other_mask;
        assign w_top_restore[gw]  = top_l.restore_mask;
        assign w_top_runbelow[gw] = top_l.run_below;
        assign w_nxt_other[gw]    = nxt_l.other_mask;
        assign w_nxt_otherpc[gw]  = nxt_l.other_pc;

        assign w_top_bt[gw]  = top_l.below_take;
        // The switch target this warp would answer with, selected off its own flag.
        assign w_nextpc[gw]  = toplive_q[gw] ? top_l.other_pc : nxt_l.other_pc;
        assign w_p_eq[gw]    = top_l.rpc == s1_pc_q;

        // The pushed entry (§2.6): `rpc` is the armed address; `run_below` and
        // `below_take` are the push-time fields, sharing one rpc compare.
        logic rpc_same;
        assign rpc_same = (sp_q[gw] != '0) && (top_l.rpc == arm_addr_q[gw]);

        entry_t push_l;
        assign push_l.rpc          = arm_addr_q[gw];
        assign push_l.other_pc     = dv_push_other_pc;
        assign push_l.other_mask   = dv_push_other_mask;
        assign push_l.restore_mask = dv_push_restore_mask;
        assign push_l.run_below    = ((run_q[gw] != '0) && rpc_same) ? run_q[gw] : '0;
        assign push_l.below_take   = toplive_q[gw] && rpc_same;
        assign w_pushent[gw] = push_l;

        // The top, spent. Built here so the state update never has to reach
        // into an array element's member.
        entry_t spent_l;
        always_comb begin
            spent_l            = top_l;
            spent_l.other_mask = '0;
        end
        assign w_topspent[gw] = spent_l;

        // `nxt_l`'s rpc is never compared (`below_take` replaces it), and its
        // restore mask and run field are read on the POP path (`g_popped`),
        // not in this slice.
        /* verilator lint_off UNUSEDSIGNAL */
        logic unused_nxt;
        /* verilator lint_on UNUSEDSIGNAL */
        assign unused_nxt = ^{nxt_l.rpc, nxt_l.restore_mask, nxt_l.run_below,
                              nxt_l.below_take};
    end
    endgenerate

    // =========================================================================
    // The resolve verdict, asked at rank s1 (EX2) and registered beside s2
    // =========================================================================
    // `p1_run == 1` is the only run a spent, matching top can have that is not
    // deep, so it stands in for `!deep`.
    logic             p1_match;
    logic             p1_toplive;
    logic             p1_nxttake;
    logic [RUN_W-1:0] p1_run;
    logic             p1_rps;       // resolve pop, then switch into `nxt`

    assign p1_match   = (sp_q[s1_warp_q] != '0) && w_p_eq[s1_warp_q];
    assign p1_toplive = toplive_q[s1_warp_q];
    assign p1_nxttake = p1_match && w_top_bt[s1_warp_q];
    assign p1_run     = run_q[s1_warp_q];
    assign p1_rps     = p1_match && !p1_toplive && (p1_run == RUN_ONE)
                     && p1_nxttake;

    logic              s2_match_q;   // top.rpc == A and the stack is non-empty
    logic              s2_sw0_q;     // switch into the TOP (no pop)
    logic              s2_rpop_q;    // the resolve pops the top
    logic              s2_deep_q;    // ... and a walk is needed (run >= 2)
    logic              s2_rps_q;     // ... and switches into the exposed nxt
    logic              s2_switch_q;  // the answer is JN_SWITCH
    logic [JOIN_N_W-1:0] s2_drain_q; // the JN_MERGE drain count
    logic [31:0]       s2_nextpc_q;  // the JN_SWITCH target

    // no-reset: consumed only under `jn_fire` / `jn_res`, whose `s2_valid_q`
    // is reset — the shadow ranks' own idiom.
    always_ff @(posedge clk) begin
        if (s1_valid_q && !wb_stall_q) begin
            s2_match_q  <= p1_match;
            s2_sw0_q    <= p1_match && p1_toplive;
            s2_rpop_q   <= p1_match && !p1_toplive;
            s2_deep_q   <= p1_match && !p1_toplive && (p1_run >= RUN_TWO);
            s2_rps_q    <= p1_rps;
            s2_switch_q <= (p1_match && p1_toplive) || p1_rps;
            s2_drain_q  <= JOIN_N_W'((p1_match && !p1_toplive && !p1_rps)
                                     ? p1_run : RUN_ONE);
            s2_nextpc_q <= w_nextpc[s1_warp_q];
        end
    end

    // =========================================================================
    // Per-warp step decode
    // =========================================================================
    // The resolve's per-warp steps are the s2 verdict gated by `jn_fire` and
    // the warp match; the walk's are its own flops. Nothing here reads a
    // compare, a zero-test or `rdr_busy`.
    logic [NUM_WARPS-1:0] w_push;      // a divergent branch parks a group here
    logic [NUM_WARPS-1:0] w_jres;      // a JOIN resolves for this warp
    logic [NUM_WARPS-1:0] w_walk;      // a drain walk advances this warp
    logic [NUM_WARPS-1:0] w_switch0;   // switch into the TOP (no pop)
    logic [NUM_WARPS-1:0] w_rpop;      // the resolve pops the top
    logic [NUM_WARPS-1:0] w_deep;      // the run is >= 2: a walk is needed
    logic [NUM_WARPS-1:0] w_pop;       // this step pops the top
    logic [NUM_WARPS-1:0] w_popswitch; // ... and switches into the exposed nxt
    logic [NUM_WARPS-1:0] w_last;      // the walk's final pop
    logic [NUM_WARPS-1:0] w_ovf;       // push past DEPTH        (cause 0x5)
    logic [NUM_WARPS-1:0] w_norpc;     // push with no armed rpc (cause 0x6)
    logic [NUM_WARPS-1:0] w_pushok;    // a push that is not a panic
    logic [NUM_WARPS-1:0] rs_load;     // a switch-ending final pop loads the slot

    generate
    for (gw = 0; gw < NUM_WARPS; gw++) begin : g_warp_step
        localparam logic [WARP_W-1:0] WID = WARP_W'(gw);

        assign w_push[gw] = dv_push && (dv_push_warp == WID);
        assign w_jres[gw] = jn_fire && (s2_warp_q == WID);
        // The walk advance is freeze-gated like `alu_unit`'s drain counter; its
        // arm, the resolve cycle's own pop, is not, as in the ALU.
        assign w_walk[gw] = wk_active_q[gw] && !wb_stall_q;

        assign w_switch0[gw] = w_jres[gw] && s2_sw0_q;
        assign w_rpop[gw]    = w_jres[gw] && s2_rpop_q;
        assign w_deep[gw]    = w_jres[gw] && s2_deep_q;

        assign w_last[gw]    = w_walk[gw] && (wk_left_q[gw] == RUN_ONE);
        assign w_pop[gw]     = w_rpop[gw] || w_walk[gw];
        // Only the LAST pop of a run can end at a live entry — the entries the
        // intermediate pops remove are spent by definition of the run.
        assign rs_load[gw]     = w_last[gw] && w_top_bt[gw];
        assign w_popswitch[gw] = (w_jres[gw] && s2_rps_q) || rs_load[gw];

        assign w_ovf[gw]    = w_push[gw] && (sp_q[gw] == SP_MAX);
        assign w_norpc[gw]  = w_push[gw] && !arm_valid_q[gw];
        assign w_pushok[gw] = w_push[gw] && !w_ovf[gw] && !w_norpc[gw];
    end
    endgenerate

    // =========================================================================
    // The per-warp stacks (rule 2: storage through an rtl/prim/ wrapper)
    // =========================================================================
    // One RAM per warp with an asynchronous read, so a pop's refill of `nxt_q`
    // lands in the pop's own cycle.
    logic [NUM_WARPS-1:0]           mem_wen;
    logic [NUM_WARPS-1:0][AD_W-1:0] mem_waddr;
    logic [NUM_WARPS-1:0][ENTRY_W-1:0] mem_wdata;
    logic [NUM_WARPS-1:0][AD_W-1:0] mem_raddr;

    generate
    for (gw = 0; gw < NUM_WARPS; gw++) begin : g_stack
        logic [ENTRY_W-1:0] rdata;

        prim_ram_mlab #(
            .WIDTH (ENTRY_W),
            .DEPTH (DEPTH)
        ) u_mem (
            .clk   (clk),
            .wen   (mem_wen[gw]),
            .waddr (mem_waddr[gw]),
            .wdata (mem_wdata[gw]),
            .raddr (mem_raddr[gw]),
            .rdata (rdata)
        );

        assign w_nxtref[gw] = rdata;

        // A push writes the new top at `sp`; a switch marks the entry it switched
        // into spent, at `sp-1` (the top) or `sp-2` (the entry a pop just exposed).
        // A pop alone writes nothing. The spent `nxt` is built here and again in
        // `g_popped` so each copy sits beside its consumer; timing-driven
        // duplication, undoing it needs a fit.
        entry_t nxtspent_l;
        always_comb begin
            nxtspent_l            = entry_t'(nxt_q[gw]);
            nxtspent_l.other_mask = '0;
        end

        always_comb begin
            mem_wen[gw]   = 1'b0;
            mem_waddr[gw] = '0;
            mem_wdata[gw] = top_q[gw];
            if (w_pushok[gw]) begin
                mem_wen[gw]   = 1'b1;
                mem_waddr[gw] = sp_q[gw][AD_W-1:0];
                mem_wdata[gw] = w_pushent[gw];
            end else if (w_switch0[gw]) begin
                mem_wen[gw]   = 1'b1;
                mem_waddr[gw] = AD_W'(sp_q[gw] - SP_ONE);
                mem_wdata[gw] = w_topspent[gw];
            end else if (w_popswitch[gw]) begin
                mem_wen[gw]   = 1'b1;
                mem_waddr[gw] = AD_W'(sp_q[gw] - SP_TWO);
                mem_wdata[gw] = nxtspent_l;
            end
        end

        // The refill reads `nxt_q`'s successor at `sp-3`; below sp == 3 it is
        // parked at `DEPTH-1` (design note, invariant 6). A function of `sp_q` alone.
        assign mem_raddr[gw] = (sp_q[gw] >= SP_THREE)
                             ? AD_W'(sp_q[gw] - SP_THREE)
                             : AD_PARK;
    end
    endgenerate

    // =========================================================================
    // State update
    // =========================================================================
    // The top a pop exposes (`nxt_q`) and the run that goes with it.
    logic [NUM_WARPS-1:0][ENTRY_W-1:0] popped_top;
    logic [NUM_WARPS-1:0][RUN_W-1:0] popped_run;

    generate
    for (gw = 0; gw < NUM_WARPS; gw++) begin : g_popped
        entry_t nxt_l;
        entry_t newtop_l;
        assign nxt_l = entry_t'(nxt_q[gw]);

        always_comb begin
            newtop_l = nxt_l;
            if (w_popswitch[gw]) begin
                newtop_l.other_mask = '0;
            end
        end
        assign popped_top[gw] = newtop_l;

        // The exposed top's run: `1 + run_below` when it is spent — which a
        // switch makes it, and which it may already have been — else 0.
        assign popped_run[gw] =
            (sp_q[gw] < SP_TWO)                       ? '0 :
            (w_popswitch[gw]
             || (nxt_l.other_mask == {LANES{1'b0}})) ? (RUN_ONE + nxt_l.run_below) :
                                                       '0;
    end
    endgenerate

    // ---- the active mask (§2.6) --------------------------------------------
    always_comb begin
        mask_d = mask_q;
        for (int unsigned w = 0; w < NUM_WARPS; w++) begin
            if (lch_valid && lch_warps[w]) begin
                mask_d[w] = {LANES{1'b1}};          // §2.6: all-ones at launch
            end else if (w_pushok[w]) begin
                mask_d[w] = mask_q[w] & ~dv_push_other_mask;
            end else if (w_switch0[w]) begin
                mask_d[w] = w_top_other[w];
            end else if (w_popswitch[w]) begin
                mask_d[w] = w_nxt_other[w];
            end else if (w_pop[w]) begin
                // Every merging pop restores; on a multi-entry run the value
                // left standing is the DEEPEST entry's, which is what §2.6's
                // drain loop arrives at.
                mask_d[w] = w_top_restore[w];
            end
        end
    end

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            mask_q <= {NUM_WARPS{{LANES{1'b1}}}};
        end else begin
            mask_q <= mask_d;
        end
    end

    // ---- the armed rpc (§2.6) ----------------------------------------------
    // SETRPC arms at issue; anything else clears at issue except a conditional
    // branch, whose own EX3 clears it. A launch clears.
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            arm_valid_q <= '0;
        end else begin
            for (int unsigned w = 0; w < NUM_WARPS; w++) begin
                if (lch_valid && lch_warps[w]) begin
                    arm_valid_q[w] <= 1'b0;
                end else if (ar_valid && (ar_warp == WARP_W'(w)) && ar_setrpc) begin
                    arm_valid_q[w] <= 1'b1;
                end else if (ar_valid && (ar_warp == WARP_W'(w)) && !ar_hold) begin
                    arm_valid_q[w] <= 1'b0;
                end else if (br_fire && (s2_warp_q == WARP_W'(w))) begin
                    arm_valid_q[w] <= 1'b0;
                end
            end
        end
    end

    // §2.6: `armed_rpc.addr = pc + sext(B-imm)`. `decode_unit` has already
    // sign-extended the B-immediate into the entry's 32-bit `imm`, so the
    // extension is not repeated here — this is an ordinary 32-bit add.
    logic [31:0] ar_addr;
    assign ar_addr = ar_pc + ar_imm;

    // no-reset: the address is only consumed when arm_valid_q (reset) is set.
    always_ff @(posedge clk) begin
        for (int unsigned w = 0; w < NUM_WARPS; w++) begin
            if (ar_valid && (ar_warp == WARP_W'(w)) && ar_setrpc) begin
                arm_addr_q[w] <= ar_addr;
            end
        end
    end

    // ---- the stack pointer, the cache pair and the run counter -------------
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            sp_q  <= '0;
            run_q <= '0;
        end else begin
            for (int unsigned w = 0; w < NUM_WARPS; w++) begin
                if (lch_valid && lch_warps[w]) begin
                    sp_q[w]  <= '0;
                    run_q[w] <= '0;
                end else if (w_pushok[w]) begin
                    sp_q[w]  <= sp_q[w] + SP_ONE;
                    run_q[w] <= '0;                  // the new top is LIVE
                end else if (w_switch0[w]) begin
                    run_q[w] <= RUN_ONE + w_top_runbelow[w];
                end else if (w_pop[w]) begin
                    sp_q[w]  <= sp_q[w] - SP_ONE;
                    run_q[w] <= popped_run[w];
                end
            end
        end
    end

    // no-reset: `top_q` / `nxt_q` are only consumed at sp >= 1 / sp >= 2, and
    // `sp_q` is reset — the tree's cache-pair idiom.
    always_ff @(posedge clk) begin
        for (int unsigned w = 0; w < NUM_WARPS; w++) begin
            if (w_pushok[w]) begin
                top_q[w] <= w_pushent[w];
                nxt_q[w] <= top_q[w];
            end else if (w_switch0[w]) begin
                top_q[w] <= w_topspent[w];           // spent; the entry STAYS
            end else if (w_pop[w]) begin
                top_q[w] <= popped_top[w];
                nxt_q[w] <= w_nxtref[w];             // the asynchronous RAM refill
            end
        end
    end

    // The live flag mirrors `top_q.other_mask != 0` at the same three write sites.
    // A push's mask is non-empty by §2.6's divergence definition, tested rather
    // than assumed. Reset for X-hygiene; read only under `sp_q != 0`.
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            toplive_q <= '0;
        end else begin
            for (int unsigned w = 0; w < NUM_WARPS; w++) begin
                if (w_pushok[w]) begin
                    toplive_q[w] <= dv_push_other_mask != {LANES{1'b0}};
                end else if (w_switch0[w]) begin
                    toplive_q[w] <= 1'b0;
                end else if (w_pop[w]) begin
                    toplive_q[w] <= !w_popswitch[w]
                                 && (w_nxt_other[w] != {LANES{1'b0}});
                end
            end
        end
    end

    // ---- the drain walk ----------------------------------------------------
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            wk_active_q <= '0;
        end else begin
            for (int unsigned w = 0; w < NUM_WARPS; w++) begin
                if (lch_valid && lch_warps[w]) begin
                    wk_active_q[w] <= 1'b0;
                end else if (w_deep[w]) begin
                    wk_active_q[w] <= 1'b1;
                end else if (w_last[w]) begin
                    wk_active_q[w] <= 1'b0;
                end
            end
        end
    end

    // no-reset: only consumed while wk_active_q (reset) is set.
    always_ff @(posedge clk) begin
        for (int unsigned w = 0; w < NUM_WARPS; w++) begin
            if (w_deep[w]) begin
                // The resolve cycle takes the first pop itself, so the walk
                // owes `run - 1`.
                wk_left_q[w] <= run_q[w] - RUN_ONE;
            end else if (w_walk[w]) begin
                wk_left_q[w] <= wk_left_q[w] - RUN_ONE;
            end
        end
    end

    // =========================================================================
    // The redirect slots
    // =========================================================================
    // Lowest pending slot first; the ALU's claim masks the present. The shared
    // encoder's zero-in/zero-out clause is exactly the idle case, and the
    // one-hot is consumed as a mask and as the output encode.
    logic [NUM_WARPS-1:0] rs_sel;
    logic                 rs_go;
    logic [NUM_WARPS-1:0] rs_gnt;

    prio_lowest_oh #(
        .WIDTH  (NUM_WARPS)
    ) u_rs_sel (
        .in_vec (rs_valid_q),
        .out_oh (rs_sel)
    );

    assign rs_go  = (rs_valid_q != {NUM_WARPS{1'b0}}) && !rdr_busy;
    assign rs_gnt = rs_go ? rs_sel : {NUM_WARPS{1'b0}};

    // A warp's slot cannot be loaded while pending: its shadow is held for
    // the slot's whole life (`rc_hold`), so no second walk of that warp can
    // end. A launch clears.
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            rs_valid_q <= '0;
        end else begin
            for (int unsigned w = 0; w < NUM_WARPS; w++) begin
                if (lch_valid && lch_warps[w]) begin
                    rs_valid_q[w] <= 1'b0;
                end else if (rs_load[w]) begin
                    rs_valid_q[w] <= 1'b1;
                end else if (rs_gnt[w]) begin
                    rs_valid_q[w] <= 1'b0;
                end
            end
        end
    end

    // no-reset: consumed only while rs_valid_q (reset) is set. The target is
    // the exposed live entry's resume PC — `nxt_q` at the final pop.
    always_ff @(posedge clk) begin
        for (int unsigned w = 0; w < NUM_WARPS; w++) begin
            if (rs_load[w]) begin
                rs_pc_q[w] <= w_nxt_otherpc[w];
            end
        end
    end

    // =========================================================================
    // Outputs
    // =========================================================================
    // The JOIN answer, off the s2 verdict; its fields are stale on a frozen
    // re-presentation.
    assign jn_valid = jn_res;

    always_comb begin
        jn_outcome = dispatch_pkg::JN_NOP;
        jn_next_pc = s2_nextpc_q;
        jn_drain_n = s2_drain_q;
        if (s2_match_q) begin
            // A live top, or one spent entry over a live one with this rpc (§2.6's
            // ragged-loop iteration): SWITCH. Otherwise MERGE; at run >= 2 the walk
            // finishes the drain.
            jn_outcome = s2_switch_q ? dispatch_pkg::JN_SWITCH
                                     : dispatch_pkg::JN_MERGE;
        end
    end

    // The shadow-clear veto and late clear (design note, invariant 9). `rc_hold`:
    // a deep resolve's cycle, every walk cycle but the completing pop, a
    // switch-ending completing pop, and every pending ungranted slot cycle.
    // `rc_clear`: a merge-ending last pop, or a slot's grant.
    always_comb begin
        rc_hold  = '0;
        rc_clear = '0;
        for (int unsigned w = 0; w < NUM_WARPS; w++) begin
            if (w_deep[w]) begin
                rc_hold[w] = 1'b1;
            end
            if (wk_active_q[w] && !w_last[w]) begin
                rc_hold[w] = 1'b1;
            end
            if (rs_load[w]) begin
                rc_hold[w] = 1'b1;
            end
            if (rs_valid_q[w] && !rs_gnt[w]) begin
                rc_hold[w] = 1'b1;
            end
            if (w_last[w] && !w_top_bt[w]) begin
                rc_clear[w] = 1'b1;
            end
            if (rs_gnt[w]) begin
                rc_clear[w] = 1'b1;
            end
        end
    end

    // The walk redirect from the granted slot: the final pop landed on a live
    // entry. A run == 1 merge-then-switch went out on the JOIN answer instead.
    // `rs_sel` is at-most-one-hot and `rs_go` excludes `rdr_busy`: an encode.
    always_comb begin
        rdr_valid  = rs_go;
        rdr_warp   = '0;
        rdr_target = '0;
        for (int unsigned w = 0; w < NUM_WARPS; w++) begin
            if (rs_sel[w]) begin
                rdr_warp   = WARP_W'(w);
                rdr_target = rs_pc_q[w];
            end
        end
    end

    // The §2.6 fatal causes. Both are properties of a push that only this unit
    // can see, and both suppress the push (`w_pushok`).
    always_comb begin
        pn_valid = 1'b0;
        pn_warp  = dv_push_warp;
        pn_pc    = s2_pc_q;
        pn_cause = CAUSE_NO_RPC;
        for (int unsigned w = 0; w < NUM_WARPS; w++) begin
            if (w_norpc[w]) begin
                pn_valid = 1'b1;
                pn_cause = CAUSE_NO_RPC;
            end else if (w_ovf[w]) begin
                pn_valid = 1'b1;
                pn_cause = CAUSE_OVERFLOW;
            end
        end
    end

    // The bundle's operand-addressing and payload fields belong to the units
    // this one only shadows: it reads the warp, the PC and the two class bits
    // out of `op`, and nothing else ever enters.
    /* verilator lint_off UNUSEDSIGNAL */
    logic unused_fields;
    /* verilator lint_on UNUSEDSIGNAL */
    assign unused_fields = ^{dp_bundle_q.rd, dp_bundle_q.rs1, dp_bundle_q.rs2,
                             dp_bundle_q.imm, dp_bundle_q.has_rd,
                             dp_bundle_q.active_mask, dp_bundle_q.op[7],
                             dp_bundle_q.op[3:0]};

    // Elaboration guards. `jn_drain_n` must carry every reachable run: §2.6 bounds stack
    // occupancy, spent entries included, at 31, so DEPTH == 1 << JOIN_N_W is admitted and a deeper
    // stack, whose count would truncate, is refused. DEPTH >= 4 keeps the parked refill
    // address above every write address below sp == 3.
    generate
    if (DEPTH > (1 << JOIN_N_W)) begin : g_drain_n_width
        reconv_stack_depth_exceeds_join_drain_count_width u_static_assert ();
    end
    if (DEPTH < 4) begin : g_depth_min
        reconv_stack_depth_must_be_at_least_four u_static_assert ();
    end
    endgenerate

endmodule
