// instr_buffer — the §4.2 per-warp instruction buffers as one unit: NUM_WARPS shift-style
// FIFOs of DEPTH entries between decode and the §4.3 scheduler, each entry carrying its
// register fields' §8 pending bits.
//
// Spec: §4.2, §4.3, §7 (x0 discard), §8.
// Sim mirror: `InstructionBuffer` (sim/include/gpu_sim/timing/instruction_buffer.h), one per
// `WarpState`.
//
// Ports:
//   push_*            COMBINATIONAL forward in, off decode's rank flops: one entry per cycle.
//   pending_q, cmt_*, set_prev_*
//                     REGISTERED forward in: the scoreboard plane, its clear port, and the
//                     previous cycle's set port.
//   pre_*             §8 pre-read rank, from/to decode: pre_take COMBINATIONAL, rest REGISTERED.
//   hd0_*, hd1_*      REGISTERED forward out: the two-deep head face, warp-major.
//   full_q, occ_q     REGISTERED backward out: committed fullness/occupancy, no pop credit.
//   hd_pop            COMBINATIONAL backward in: the scheduler's per-warp pop.
//   flush_oh          REGISTERED backward in: the §4.2 redirect, one-hot or zero.
//
// Invariants:
//   1. A warp's valid bits are contiguous from slot 0, so hd0 is slot 0, hd1 is slot 1, and
//      occ_q[w][k-1] means "warp w holds at least k entries".
//   2. A flush beats a same-cycle push and pop of its warp; a pop and a push compose, pop
//      first; a push with no free slot after the shift is dropped. No entry is overwritten.
//   3. During cycle t, a valid slot's pend_q[w][k][f] is (pending(t-1) & ~clr(t-1)) at its field f.
//   4. An entry and its pending bits take the same three-way select and never separate.
//
// Design note: resources/rtl_units/instr_buffer.md
module instr_buffer #(
    parameter int unsigned NUM_WARPS = issue_pkg::NUM_WARPS,
    parameter int unsigned WARP_W    = issue_pkg::WARP_W,
    // §4.2's buffer depth. DEPTH >= 2: the head face is two entries deep.
    parameter int unsigned DEPTH     = 3
) (
    input  logic                                       clk,
    input  logic                                       rst_n,

    // ---- decode push face in (COMBINATIONAL forward, §4.2) -----------------
    // Off decode's rank flops, in the rank's second cycle. `push_oh` names the warp, one-hot
    // or zero, and is the per-warp write enable. Gated upstream by `full_q`.
    input  logic [NUM_WARPS-1:0]                       push_oh,
    input  issue_pkg::ib_entry_t                       push_entry,
    // The pushed entry's three pending bits, formed by decode from the pre-read rank: for a
    // push in cycle N, `(pending(N) & ~clr(N))` at its fields, what the slot owes in N+1.
    input  logic [issue_pkg::IB_PEND_W-1:0]            push_pend_bits,

    // ---- scoreboard pending source in (§8) --------------------------------
    // `scoreboard`'s committed plane (REGISTERED forward), read only by the pre-read rank.
    input  logic [NUM_WARPS-1:0][issue_pkg::NUM_REGS-1:0] pending_q,
    // The scoreboard's clear port (`wb_arbiter`'s committed-writeback pulse, REGISTERED
    // forward); a clear naming x0 is a no-op, as in the scoreboard (§7).
    input  logic                                       cmt_valid_q,
    input  logic [WARP_W-1:0]                          cmt_warp_q,
    input  logic [issue_pkg::DEST_W-1:0]               cmt_dest_q,
    // The previous cycle's set port (REGISTERED forward): the issue stage's `sb_set_*` face
    // registered once, x0 discarded. The set the scoreboard applied at the last edge, which
    // `pend_q` leaves out (invariant 3) and the slot update folds in.
    input  logic                                       set_prev_valid_q,
    input  logic [WARP_W-1:0]                          set_prev_warp_q,
    input  logic [issue_pkg::DEST_W-1:0]               set_prev_reg_q,

    // ---- §8 pre-read rank (from/to decode) --------------------------------
    // `pre_take` is decode's COMBINATIONAL `fd_take`, this rank's enable. `pre_warp` and the low
    // DEST_W-1 bits of the word's raw rs1 / rs2 / rd fields address the read. Each `pre_*_h_q`
    // holds both register-file halves: index [k] is register {k, field[DEST_W-2:0]}, and decode
    // applies the top field bit.
    input  logic                                       pre_take,
    input  logic [WARP_W-1:0]                          pre_warp,
    input  logic [issue_pkg::DEST_W-2:0]               pre_rs1_ix,
    input  logic [issue_pkg::DEST_W-2:0]               pre_rs2_ix,
    input  logic [issue_pkg::DEST_W-2:0]               pre_rd_ix,
    output logic [1:0]                                 pre_rs1_h_q,
    output logic [1:0]                                 pre_rs2_h_q,
    output logic [1:0]                                 pre_rd_h_q,

    // ---- two-deep head face out (REGISTERED forward, §4.2/§4.3) -----------
    // Pin-for-pin `issue_cluster`'s head inputs. Warp w occupies bits
    // [w*issue_pkg::IB_ENTRY_W +: IB_ENTRY_W]; an entry is meaningful only while its valid is set.
    output logic [NUM_WARPS-1:0]                       hd0_valid_q,
    output logic [NUM_WARPS*issue_pkg::IB_ENTRY_W-1:0] hd0_entry_q,
    output logic [NUM_WARPS-1:0]                       hd1_valid_q,
    output logic [NUM_WARPS*issue_pkg::IB_ENTRY_W-1:0] hd1_entry_q,
    // The head entries' pending bits, warp w at [w*IB_PEND_W +: IB_PEND_W], indexed by
    // `issue_pkg::IB_PEND_RS1` / `_RS2` / `_RD`; meaningful only while the valid is set.
    output logic [NUM_WARPS*issue_pkg::IB_PEND_W-1:0]  hd0_pend_q,
    output logic [NUM_WARPS*issue_pkg::IB_PEND_W-1:0]  hd1_pend_q,

    // ---- decode backpressure out (REGISTERED backward, §4.2) --------------
    // Committed per-warp fullness with no same-cycle pop credit (the sim's `is_full()`); a set
    // bit holds decode's pending entry.
    output logic [NUM_WARPS-1:0]                       full_q,

    // ---- committed occupancy out (REGISTERED backward, §4.2) --------------
    // The valid array, slot 0 = head, no pop credit; `full_q` is `occ_q[w][DEPTH-1]`. Read by
    // fetch's eligibility gate, which counts in-flight instructions against the free slots.
    output logic [NUM_WARPS-1:0][DEPTH-1:0]            occ_q,

    // ---- backward control in ----------------------------------------------
    // `hd_pop` (COMBINATIONAL): `issue_cluster`'s pop, advancing the warp's pair at this edge;
    // correct for any warp subset.
    input  logic [NUM_WARPS-1:0]                       hd_pop,
    // `flush_oh`: the §4.2 redirect, REGISTERED, one-hot or zero; clears the warp's valids at
    // this edge (invariant 2).
    input  logic [NUM_WARPS-1:0]                       flush_oh
);

    // Body aliases: qualify once (rtl_coding_standard.md § Imports).
    localparam int unsigned ENT_W  = issue_pkg::IB_ENTRY_W;
    localparam int unsigned PEND_W = issue_pkg::IB_PEND_W;
    localparam int unsigned P_RS1  = issue_pkg::IB_PEND_RS1;
    localparam int unsigned P_RS2  = issue_pkg::IB_PEND_RS2;
    localparam int unsigned P_RD   = issue_pkg::IB_PEND_RD;
    localparam int unsigned REG_W  = issue_pkg::DEST_W;
    localparam int unsigned NREGS  = issue_pkg::NUM_REGS;

    localparam logic [NUM_WARPS-1:0] WARP_ONE = {{(NUM_WARPS-1){1'b0}}, 1'b1};

    // ---- state: the packed per-warp entry arrays --------------------------
    logic [NUM_WARPS-1:0][DEPTH-1:0]            valid_q;
    logic [NUM_WARPS-1:0][DEPTH-1:0][ENT_W-1:0] entry_q;
    logic [NUM_WARPS-1:0][DEPTH-1:0]            valid_d;
    logic [NUM_WARPS-1:0][DEPTH-1:0][ENT_W-1:0] entry_d;

    // Each slot's pending bits, and `pend_upd`: the value they take if the slot keeps its
    // entry, which the hold reads at slot i and the shift at slot i+1.
    logic [NUM_WARPS-1:0][DEPTH-1:0][PEND_W-1:0] pend_q;
    logic [NUM_WARPS-1:0][DEPTH-1:0][PEND_W-1:0] pend_d;
    logic [NUM_WARPS-1:0][DEPTH-1:0][PEND_W-1:0] pend_upd;

    // The free-slot select, the post-shift valid image and the per-bit select
    // terms the next-state AND-OR reads.
    logic [NUM_WARPS-1:0][DEPTH-1:0]            wr_oh_hold;
    logic [NUM_WARPS-1:0][DEPTH-1:0]            wr_oh_pop;
    logic [NUM_WARPS-1:0][DEPTH-1:0]            wr_oh;
    logic [NUM_WARPS-1:0][DEPTH-1:0]            v_shift;
    logic [NUM_WARPS-1:0][DEPTH-1:0]            wr_sel;
    logic [NUM_WARPS-1:0][DEPTH-1:0]            mv_sel;
    logic [NUM_WARPS-1:0][DEPTH-1:0]            hold_sel;
    logic [NUM_WARPS-1:0][DEPTH-1:0][ENT_W-1:0] mv_src;

    // `push_oh` and `flush_oh` are one-hot per-warp enables; `push_entry` is stored opaque, and
    // only the pending update reads members, from a scalar copy.

    // ---- write select -------------------------------------------------------
    // `wr_oh`: the lowest slot free after this cycle's shift, one-hot, or zero when none is.
    // Both pop cases are formed from the committed valids and `hd_pop` selects, keeping the
    // pop out of series with the scan.
    always_comb begin
        wr_oh_hold = '0;
        wr_oh_pop  = '0;
        wr_oh      = '0;
        v_shift    = '0;
        wr_sel     = '0;
        mv_sel     = '0;
        hold_sel   = '0;
        for (int unsigned w = 0; w < NUM_WARPS; w++) begin
            wr_oh_hold[w][0] = ~valid_q[w][0];
            wr_oh_pop[w][0]  = ~valid_q[w][1];
            for (int unsigned i = 1; i < DEPTH; i++) begin
                wr_oh_hold[w][i] = ~valid_q[w][i] & valid_q[w][i-1];
                if (i == DEPTH - 1) begin
                    // A pop empties the top slot; it is the lowest free one when
                    // the slot below is filled by the shift.
                    wr_oh_pop[w][i] = valid_q[w][DEPTH-1];
                end else begin
                    wr_oh_pop[w][i] = ~valid_q[w][i+1] & valid_q[w][i];
                end
            end
            for (int unsigned i = 0; i < DEPTH; i++) begin
                v_shift[w][i] = hd_pop[w] ? ((i == DEPTH - 1)
                                             ? 1'b0 : valid_q[w][i+1])
                                          : valid_q[w][i];
                wr_oh[w][i]   = hd_pop[w] ? wr_oh_pop[w][i]
                                          : wr_oh_hold[w][i];
                // Disjoint and exhaustive: written, shifted into, or held.
                wr_sel[w][i]   =  push_oh[w] & wr_oh[w][i];
                mv_sel[w][i]   = ~wr_sel[w][i] &  hd_pop[w];
                hold_sel[w][i] = ~wr_sel[w][i] & ~hd_pop[w];
            end
        end
    end

    // Shift source: slot i+1, except the top slot, which keeps its stale data on a pop (its
    // cleared valid frees it).
    always_comb begin
        mv_src = entry_q;
        for (int unsigned w = 0; w < NUM_WARPS; w++) begin
            for (int unsigned i = 0; i < DEPTH - 1; i++) begin
                mv_src[w][i] = entry_q[w][i+1];
            end
        end
    end

    // ---- pending-bit maintenance (§8) ---------------------------------------
    // x0 discards matching `scoreboard`'s (§7); otherwise a field naming x0 would false-block.
    logic set_arm;
    logic clr_arm;
    assign set_arm = set_prev_valid_q && (set_prev_reg_q != {REG_W{1'b0}});
    assign clr_arm = cmt_valid_q      && (cmt_dest_q     != {REG_W{1'b0}});

    logic [NUM_WARPS-1:0] set_here;
    logic [NUM_WARPS-1:0] clr_here;
    assign set_here = set_arm ? (WARP_ONE << set_prev_warp_q)
                             : {NUM_WARPS{1'b0}};
    assign clr_here = clr_arm ? (WARP_ONE << cmt_warp_q)
                             : {NUM_WARPS{1'b0}};

    // ---- §8 pre-read rank: the one indexed read of the plane -----------------
    // Captures `(pending & ~clr)` of this cycle at the word's raw fields. `set_prev` is not
    // applied: `pending_q` already contains it. The register select is the only part launched
    // by the image's read register, so it is a 16:1 per half with the top bit deferred.
    logic [NREGS-1:0]     pre_word;
    logic                 pre_clr_w;
    logic [NREGS-1:0]     pre_clr_oh;
    logic [NREGS-1:0]     pre_word_c;
    logic [NREGS/2-1:0]   pre_half_lo;
    logic [NREGS/2-1:0]   pre_half_hi;
    logic [1:0]           pre_rs1_h_d;
    logic [1:0]           pre_rs2_h_d;
    logic [1:0]           pre_rd_h_d;

    assign pre_word    = pending_q[pre_warp];
    assign pre_clr_w   = clr_arm && (cmt_warp_q == pre_warp);
    assign pre_clr_oh  = pre_clr_w
                       ? ({{(NREGS-1){1'b0}}, 1'b1} << cmt_dest_q)
                       : {NREGS{1'b0}};
    assign pre_word_c  = pre_word & ~pre_clr_oh;

    assign pre_half_lo = pre_word_c[NREGS/2-1:0];
    assign pre_half_hi = pre_word_c[NREGS-1:NREGS/2];

    assign pre_rs1_h_d = {pre_half_hi[pre_rs1_ix], pre_half_lo[pre_rs1_ix]};
    assign pre_rs2_h_d = {pre_half_hi[pre_rs2_ix], pre_half_lo[pre_rs2_ix]};
    assign pre_rd_h_d  = {pre_half_hi[pre_rd_ix],  pre_half_lo[pre_rd_ix]};

    // no-reset: the captured halves are consumed only on the first cycle of
    // the decode rank's occupancy, which its own reset-cleared valid and
    // freshness bits qualify.
    always_ff @(posedge clk) begin
        if (pre_take) begin
            pre_rs1_h_q <= pre_rs1_h_d;
            pre_rs2_h_q <= pre_rs2_h_d;
            pre_rd_h_q  <= pre_rd_h_d;
        end
    end

    // pend_upd = (pend_q | set_prev) & ~clr at the slot's own fields (design note, "Why the
    // pending-bit contract holds").
    function automatic logic pend_next(input logic pend, input logic [REG_W-1:0] field,
                                       input logic set_w, input logic [REG_W-1:0] set_reg,
                                       input logic clr_w, input logic [REG_W-1:0] clr_reg);
        pend_next = (pend || (set_w && (set_reg == field))) && !(clr_w && (clr_reg == field));
    endfunction

    logic [NUM_WARPS-1:0][DEPTH-1:0] unused_slot_bits;

    genvar gpw;
    genvar gpk;
    generate
    for (gpw = 0; gpw < NUM_WARPS; gpw++) begin : g_pend_w
        for (gpk = 0; gpk < DEPTH; gpk++) begin : g_pend_k
            // A scalar copy: a member select of an array element is outside the
            // frontend subset (rtl_coding_standard.md § The subset is pinned
            // empirically). Unread fields are sunk rather than waived.
            issue_pkg::ib_entry_t se;
            assign se = entry_q[gpw][gpk];
            assign unused_slot_bits[gpw][gpk] = ^se;

            assign pend_upd[gpw][gpk][P_RS1] = pend_next(pend_q[gpw][gpk][P_RS1], se.rs1,
                                                         set_here[gpw], set_prev_reg_q,
                                                         clr_here[gpw], cmt_dest_q);
            assign pend_upd[gpw][gpk][P_RS2] = pend_next(pend_q[gpw][gpk][P_RS2], se.rs2,
                                                         set_here[gpw], set_prev_reg_q,
                                                         clr_here[gpw], cmt_dest_q);
            assign pend_upd[gpw][gpk][P_RD]  = pend_next(pend_q[gpw][gpk][P_RD],  se.rd,
                                                         set_here[gpw], set_prev_reg_q,
                                                         clr_here[gpw], cmt_dest_q);
        end
    end
    endgenerate

    // ---- next state: one three-way one-hot select per bit --------------------
    // Pop and push compose because `wr_oh` is against the shifted image. Flush masks only the
    // valids; a flushed slot may still take this cycle's write, which nothing reads.
    always_comb begin
        valid_d = '0;
        entry_d = '0;
        pend_d  = '0;
        for (int unsigned w = 0; w < NUM_WARPS; w++) begin
            for (int unsigned i = 0; i < DEPTH; i++) begin
                valid_d[w][i] = ~flush_oh[w] &
                                (v_shift[w][i] | wr_sel[w][i]);
                entry_d[w][i] = ({ENT_W{wr_sel[w][i]}}   & push_entry)
                              | ({ENT_W{mv_sel[w][i]}}   & mv_src[w][i])
                              | ({ENT_W{hold_sel[w][i]}} & entry_q[w][i]);
                // Same select as the entry (invariant 4); the top slot's shift
                // source is itself, as in `mv_src`.
                pend_d[w][i] = ({PEND_W{wr_sel[w][i]}}   & push_pend_bits)
                             | ({PEND_W{mv_sel[w][i]}}   & ((i == DEPTH - 1)
                                                            ? pend_upd[w][i]
                                                            : pend_upd[w][i+1]))
                             | ({PEND_W{hold_sel[w][i]}} & pend_upd[w][i]);
            end
        end
    end

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            valid_q <= '0;
        end else begin
            valid_q <= valid_d;
        end
    end

    // no-reset: entry_q[w][i] is consumed only while valid_q[w][i] (reset) is
    // set. The per-warp enable is behavior-identical to an unconditional
    // update: a warp's entries change only on its own pop or push.
    always_ff @(posedge clk) begin
        for (int unsigned w = 0; w < NUM_WARPS; w++) begin
            if (hd_pop[w] || push_oh[w]) begin
                entry_q[w] <= entry_d[w];
            end
        end
    end

    // No clock enable: the scoreboard commits ungated (§8), so a slot's bits move on cycles
    // its entry does not.
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            pend_q <= '0;
        end else begin
            pend_q <= pend_d;
        end
    end

    // ---- head face: slots 0 and 1, no selection (invariant 1) ---------------
    genvar gw;
    generate
    for (gw = 0; gw < NUM_WARPS; gw++) begin : g_face
        assign hd0_valid_q[gw]                = valid_q[gw][0];
        assign hd1_valid_q[gw]                = valid_q[gw][1];
        assign hd0_entry_q[gw*ENT_W +: ENT_W] = entry_q[gw][0];
        assign hd1_entry_q[gw*ENT_W +: ENT_W] = entry_q[gw][1];
        assign hd0_pend_q[gw*PEND_W +: PEND_W] = pend_q[gw][0];
        assign hd1_pend_q[gw*PEND_W +: PEND_W] = pend_q[gw][1];
        assign full_q[gw]                     = valid_q[gw][DEPTH-1];
    end
    endgenerate

    // The valid array itself; `full_q` is its top bit.
    assign occ_q = valid_q;

endmodule
