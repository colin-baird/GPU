// scoreboard -- the §8 state block: the per-(warp, register) GPRF pending bits and the three
// per-warp outstanding counters (tensor §4.6.1, copy §4.6.2, LSU §5.2/§5.2.1).
//
// Spec: §8 (pending and counters, clear timing), §4.3 (RAW/WAW and cap gates), §4.7 (freeze),
// §7 (x0). Sim mirror: timing/scoreboard.h (Scoreboard; ScoreboardBits is this flop set).
//
// The unit stores; it does not decide. Whether a bit is armed (RAW/WAW eligibility, the
// has_rd && rd != 0 rule, §8's fully-inactive-global-load suppression) is the scheduler's.
// Every input presented during cycle N lands at N's edge and is visible from N+1, so the
// scheduler's minimum RAW latency is one cycle (§4.7 "No forwarding").
//
// Ports:
//   sb_set_*      from the warp scheduler at issue, per warp, one-hot-or-zero.
//   cmt_*         REGISTERED forward in: wb_arbiter's committed-writeback pulse (never frozen).
//   tinc/cinc/linc_oh  counter increments from the scheduler at issue, one-hot-or-zero.
//   tcomp_*       COMBINATIONAL backward in: tensor_cmd_fe completion (timing_discipline row 22).
//   ccomp_*_q     REGISTERED forward in: copy_engine descriptor completion (row 26).
//   gdec_*        COMBINATIONAL backward in: gather-file writeback release (row 28).
//   gxd_*_q       REGISTERED forward in: gather-file x0 drop (§5.2.1), freeze-exempt.
//   eret_*_q      REGISTERED forward in: coalescer entry retire (row 29).
//   pending_q, outstanding_*_q  REGISTERED forward out: the committed planes, warp-major.
//
// Invariants:
//   1. No stall input: every flop commits on every cycle, frozen or not (§8, §4.7, row 8).
//   2. Increments arrive only at issue, so a frozen cycle carries decrements only.
//   3. Each completion pulse is consumed exactly once, on its own cycle.
//   4. Register 0 is never pending: a set naming reg 0 and a clear naming dest 0 are no-ops.
//   5. Every counter's next value is one sum of all its deltas (in [-3, +1] for LSU).
//   6. Counters wrap with no saturation; the §4.3 issue caps (each <= 255) keep them in range.
module scoreboard #(
    parameter int unsigned NUM_WARPS = issue_pkg::NUM_WARPS,
    parameter int unsigned WARP_W    = issue_pkg::WARP_W,
    parameter int unsigned NUM_REGS  = issue_pkg::NUM_REGS,
    parameter int unsigned DEST_W    = issue_pkg::DEST_W,
    parameter int unsigned CNT_W     = issue_pkg::OUTSTANDING_W
) (
    input  logic                clk,
    input  logic                rst_n,

    // ---- GPRF pending set face (§8, §4.3)
    // Presented during N with the issue decision, visible on pending_q from N+1. sb_set_oh is
    // one-hot-or-zero (one issue per cycle; the producer owes it). sb_set_reg_w[w] is valid only
    // while sb_set_oh[w]; a per-warp field keeps each row's write decode warp-local.
    input  logic [NUM_WARPS-1:0]             sb_set_oh,
    input  logic [NUM_WARPS-1:0][DEST_W-1:0] sb_set_reg_w,

    // ---- GPRF pending clear face (§8, §4.7)
    // wb_arbiter's committed-writeback pulse; clears (cmt_warp_q, cmt_dest_q) when
    // cmt_dest_q != 0. The x0 test is this module's: wb_arbiter pulses for x0 winners too.
    input  logic                cmt_valid_q,
    input  logic [WARP_W-1:0]   cmt_warp_q,
    input  logic [DEST_W-1:0]   cmt_dest_q,

    // ---- outstanding-TENSOR counter faces (§4.6.1, §8)
    // Increment at the issue of a TMEM writer (TMMA/TMEMLD/TMEMZ). Decrement: tensor_cmd_fe's
    // completion, at most one per cycle (the orchestrator FIFO head retires one op at a time).
    input  logic [NUM_WARPS-1:0] tinc_oh,
    input  logic                tcomp_valid,
    input  logic [WARP_W-1:0]   tcomp_warp,

    // ---- outstanding-COPY counter faces (§2.7, §4.6.2, §8)
    // Increment at CPASYNC issue. Decrement: copy_engine's descriptor completion (its last
    // scratchpad write), at most one per cycle. Read only by the CPWAIT gate.
    input  logic [NUM_WARPS-1:0] cinc_oh,
    input  logic                ccomp_valid_q,
    input  logic [WARP_W-1:0]   ccomp_warp_q,

    // ---- outstanding-LSU faces (§5.2, §5.2.1): increment at global load/store issue; the
    // three decrements partition the entries but are independent in time:
    //   gdec_*  a load's packet taken by the arbiter (the composition folds the grant in).
    //   gxd_*   a live-lane x0 load released without presenting; without it the count leaks.
    //   eret_*  entry retire: the only completion of a store or a fully inactive load, which
    //           is why §8 suppresses the pending set for a fully inactive global load.
    input  logic [NUM_WARPS-1:0] linc_oh,
    input  logic                gdec_valid,
    input  logic [WARP_W-1:0]   gdec_warp,
    input  logic                gxd_valid_q,
    input  logic [WARP_W-1:0]   gxd_warp_q,
    input  logic                eret_valid_q,
    input  logic [WARP_W-1:0]   eret_warp_q,

    // ---- committed state out (§4.3, §8): bit 0 of every pending word is constant zero.
    output logic [NUM_WARPS-1:0][NUM_REGS-1:0] pending_q,
    output logic [NUM_WARPS-1:0][CNT_W-1:0]    outstanding_tensor_q,
    output logic [NUM_WARPS-1:0][CNT_W-1:0]    outstanding_copy_q,
    output logic [NUM_WARPS-1:0][CNT_W-1:0]    outstanding_lsu_q
);

    // Width-exact unit constants (no bare literals in the arithmetic below).
    localparam logic [CNT_W-1:0]     CNT_ONE  = {{(CNT_W-1){1'b0}}, 1'b1};
    localparam logic [NUM_WARPS-1:0] WARP_ONE = {{(NUM_WARPS-1){1'b0}}, 1'b1};
    localparam logic [NUM_REGS-1:0]  REG_ONE  = {{(NUM_REGS-1){1'b0}}, 1'b1};

    // genvar declared outside the loop header (rtl_coding_standard.md).
    genvar gw;

    // ---- x0-qualified clear enable (§7, §4.7)
    logic clr_arm;
    assign clr_arm = cmt_valid_q && (cmt_dest_q != {DEST_W{1'b0}});

    // ---- clear face's warp and register one-hots (one warp per cycle)
    logic [NUM_WARPS-1:0] clr_warp_oh;
    logic [NUM_REGS-1:0]  clr_reg_oh;
    assign clr_warp_oh = clr_arm ? (WARP_ONE << cmt_warp_q) : {NUM_WARPS{1'b0}};
    assign clr_reg_oh  = clr_arm ? (REG_ONE  << cmt_dest_q) : {NUM_REGS{1'b0}};

    // The completion faces, decoded the same way; each names at most one warp per cycle.
    logic [NUM_WARPS-1:0] tdec_oh;
    logic [NUM_WARPS-1:0] cdec_oh;
    logic [NUM_WARPS-1:0] gdec_oh;
    logic [NUM_WARPS-1:0] gxd_oh;
    logic [NUM_WARPS-1:0] edec_oh;
    assign tdec_oh = tcomp_valid   ? (WARP_ONE << tcomp_warp)   : {NUM_WARPS{1'b0}};
    assign cdec_oh = ccomp_valid_q ? (WARP_ONE << ccomp_warp_q) : {NUM_WARPS{1'b0}};
    assign gdec_oh = gdec_valid    ? (WARP_ONE << gdec_warp)    : {NUM_WARPS{1'b0}};
    assign gxd_oh  = gxd_valid_q   ? (WARP_ONE << gxd_warp_q)   : {NUM_WARPS{1'b0}};
    assign edec_oh = eret_valid_q  ? (WARP_ONE << eret_warp_q)  : {NUM_WARPS{1'b0}};

    // ---- per-row set column select: row w decodes its own register field. A set naming
    // register 0 leaves the select all-zero, so bit 0 never leaves reset (the x0 rule).
    logic [NUM_WARPS-1:0]                set_arm_w;
    logic [NUM_WARPS-1:0][NUM_REGS-1:0]  set_reg_oh_w;

    // ---- per-warp counter next values
    // The increment arrives last (formed the same cycle at issue), so it stays out of the
    // carry chain: base = committed minus decrements, base_p1 = base + 1, and the increment
    // selects. Equal mod 2**CNT_W to summing every delta in one expression.
    logic [NUM_WARPS-1:0][CNT_W-1:0] ten_base;
    logic [NUM_WARPS-1:0][CNT_W-1:0] ten_base_p1;
    logic [NUM_WARPS-1:0][CNT_W-1:0] cpy_base;
    logic [NUM_WARPS-1:0][CNT_W-1:0] cpy_base_p1;
    logic [NUM_WARPS-1:0][CNT_W-1:0] lsu_base;
    logic [NUM_WARPS-1:0][CNT_W-1:0] lsu_base_p1;

    generate
    for (gw = 0; gw < NUM_WARPS; gw++) begin : g_row
        assign set_arm_w[gw] = sb_set_oh[gw]
                            && (sb_set_reg_w[gw] != {DEST_W{1'b0}});
        assign set_reg_oh_w[gw] = set_arm_w[gw]
                                ? (REG_ONE << sb_set_reg_w[gw])
                                : {NUM_REGS{1'b0}};

        // The tensor and copy files take one decrement edge each.
        logic [CNT_W-1:0] ten_dec;
        logic [CNT_W-1:0] cpy_dec;
        assign ten_dec = tdec_oh[gw] ? CNT_ONE : {CNT_W{1'b0}};
        assign cpy_dec = cdec_oh[gw] ? CNT_ONE : {CNT_W{1'b0}};
        assign ten_base[gw]    = outstanding_tensor_q[gw] - ten_dec;
        assign ten_base_p1[gw] = outstanding_tensor_q[gw] - ten_dec + CNT_ONE;
        assign cpy_base[gw]    = outstanding_copy_q[gw] - cpy_dec;
        assign cpy_base_p1[gw] = outstanding_copy_q[gw] - cpy_dec + CNT_ONE;

        // The LSU file takes three, any subset of which can name one warp on one cycle; their
        // 2-bit population count is subtracted once.
        logic [1:0]       lsu_dn;
        logic [CNT_W-1:0] lsu_dec;
        assign lsu_dn = {1'b0, gdec_oh[gw]} + {1'b0, gxd_oh[gw]}
                      + {1'b0, edec_oh[gw]};
        assign lsu_dec = {{(CNT_W-2){1'b0}}, lsu_dn};
        assign lsu_base[gw]    = outstanding_lsu_q[gw] - lsu_dec;
        assign lsu_base_p1[gw] = outstanding_lsu_q[gw] - lsu_dec + CNT_ONE;
    end
    endgenerate

    // ---- GPRF pending plane (§8)
    // Clear then set: a same-cycle set and clear of one (warp, register) resolves set-wins,
    // the set belonging to the newer writer. §4.3's WAW gate makes the case unreachable.
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            pending_q <= '0;
        end else begin
            for (int unsigned w = 0; w < NUM_WARPS; w++) begin
                pending_q[w] <=
                    (pending_q[w] & ~(clr_warp_oh[w] ? clr_reg_oh : {NUM_REGS{1'b0}}))
                    | set_reg_oh_w[w];
            end
        end
    end

    // ---- the three outstanding-counter families (§8)
    // Each next value is its precomputed pair selected by its increment; the decrements are
    // inside both arms, so a same-cycle increment and decrement compose.
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            outstanding_tensor_q <= '0;
            outstanding_copy_q   <= '0;
            outstanding_lsu_q    <= '0;
        end else begin
            for (int unsigned w = 0; w < NUM_WARPS; w++) begin
                outstanding_tensor_q[w] <= tinc_oh[w] ? ten_base_p1[w]
                                                      : ten_base[w];
                outstanding_copy_q[w]   <= cinc_oh[w] ? cpy_base_p1[w]
                                                      : cpy_base[w];
                outstanding_lsu_q[w]    <= linc_oh[w] ? lsu_base_p1[w]
                                                      : lsu_base[w];
            end
        end
    end

endmodule
